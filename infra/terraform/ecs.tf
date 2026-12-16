locals {
  ecr         = { for k, r in aws_ecr_repository.repos : k => r.repository_url }
  redis_url   = "rediss://${aws_elasticache_replication_group.redis.primary_endpoint_address}:6379/0"
  secret_arn  = aws_secretsmanager_secret.app.arn
  site_config = "s3://${aws_s3_bucket.models.bucket}/configs/cameras.yaml"
  log_opts = {
    "awslogs-group"  = aws_cloudwatch_log_group.app.name
    "awslogs-region" = var.region
  }
}

resource "aws_cloudwatch_log_group" "app" {
  name              = "/ecs/${var.name}-${var.env}"
  retention_in_days = 30
}

resource "aws_ecs_cluster" "main" {
  name = "${var.name}-${var.env}"
  setting {
    name  = "containerInsights"
    value = "enabled"
  }
}

# ------------------------------------------------------------------ GPU capacity
data "aws_ssm_parameter" "ecs_gpu_ami" {
  name = "/aws/service/ecs/optimized-ami/amazon-linux-2/gpu/recommended/image_id"
}

resource "aws_launch_template" "gpu" {
  name_prefix   = "${var.name}-gpu-"
  image_id      = data.aws_ssm_parameter.ecs_gpu_ami.value
  instance_type = var.gpu_instance_type
  iam_instance_profile { arn = aws_iam_instance_profile.gpu.arn }
  vpc_security_group_ids = [aws_security_group.inference.id]
  metadata_options {
    http_tokens = "required" # IMDSv2 only
  }
  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size = 100 # Triton image is ~15 GB
      volume_type = "gp3"
      encrypted   = true
    }
  }
  user_data = base64encode(<<-EOT
    #!/bin/bash
    echo ECS_CLUSTER=${aws_ecs_cluster.main.name} >> /etc/ecs/ecs.config
    echo ECS_ENABLE_GPU_SUPPORT=true >> /etc/ecs/ecs.config
    echo ECS_IMAGE_PULL_BEHAVIOR=prefer-cached >> /etc/ecs/ecs.config
  EOT
  )
}

resource "aws_autoscaling_group" "gpu" {
  name_prefix           = "${var.name}-gpu-"
  vpc_zone_identifier   = module.vpc.private_subnets
  min_size              = 0
  max_size              = var.gpu_shards + 1 # +1 headroom for rolling deploys
  desired_capacity      = var.gpu_shards
  protect_from_scale_in = true
  launch_template {
    id      = aws_launch_template.gpu.id
    version = "$Latest"
  }
  tag {
    key                 = "AmazonECSManaged"
    value               = "true"
    propagate_at_launch = true
  }
  lifecycle { ignore_changes = [desired_capacity] }
}

resource "aws_ecs_capacity_provider" "gpu" {
  name = "${var.name}-${var.env}-gpu"
  auto_scaling_group_provider {
    auto_scaling_group_arn         = aws_autoscaling_group.gpu.arn
    managed_termination_protection = "ENABLED"
    managed_scaling {
      status          = "ENABLED"
      target_capacity = 100
    }
  }
}

resource "aws_ecs_cluster_capacity_providers" "main" {
  cluster_name       = aws_ecs_cluster.main.name
  capacity_providers = [aws_ecs_capacity_provider.gpu.name, "FARGATE"]
}

# ------------------------------------------------------------------ inference: triton + pipeline
# One task = one GPU. Pipeline talks to Triton on localhost (awsvpc shares the network ns).
resource "aws_ecs_task_definition" "inference" {
  count                    = var.gpu_shards
  family                   = "${var.name}-${var.env}-inference-${count.index}"
  network_mode             = "awsvpc"
  requires_compatibilities = ["EC2"]
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.inference_task.arn
  cpu                      = 3584  # g5.xlarge: 4 vCPU, leave headroom for the ECS agent
  memory                   = 14336

  container_definitions = jsonencode([
    {
      name                 = "triton"
      image                = "${local.ecr["triton"]}:${var.image_tag}"
      essential            = true
      resourceRequirements = [{ type = "GPU", value = "1" }]
      environment = [
        { name = "MODEL_REPOSITORY", value = "s3://${aws_s3_bucket.models.bucket}/production/model_repository" },
        { name = "AWS_DEFAULT_REGION", value = var.region },
      ]
      linuxParameters = { sharedMemorySize = 1024 }
      portMappings    = [{ containerPort = 8001 }, { containerPort = 8002 }]
      healthCheck = {
        command     = ["CMD-SHELL", "curl -sf localhost:8000/v2/health/ready || exit 1"]
        interval    = 15, timeout = 5, retries = 5, startPeriod = 180
      }
      logConfiguration = { logDriver = "awslogs", options = merge(local.log_opts, { "awslogs-stream-prefix" = "triton" }) }
    },
    {
      name      = "pipeline"
      image     = "${local.ecr["pipeline"]}:${var.image_tag}"
      essential = true
      dependsOn = [{ containerName = "triton", condition = "HEALTHY" }]
      environment = [
        { name = "VISIONOPS_ENV", value = var.env },
        { name = "VISIONOPS_SHARD", value = "${count.index}/${var.gpu_shards}" },
        { name = "VISIONOPS_DETECTOR_BACKEND", value = "triton" },
        { name = "VISIONOPS_TRITON_URL", value = "localhost:8001" },
        { name = "VISIONOPS_REDIS_URL", value = local.redis_url },
        { name = "VISIONOPS_SITE_CONFIG", value = local.site_config },
        { name = "VISIONOPS_SNAPSHOT_DIR", value = "s3://${aws_s3_bucket.snapshots.bucket}/events" },
      ]
      # Each key of the JSON secret becomes an env var referenced as ${CAM_...} in cameras.yaml.
      secrets = [
        { name = "CAM_GATE_PASSWORD", valueFrom = "${local.secret_arn}:CAM_GATE_PASSWORD::" },
        { name = "CAM_LOBBY_PASSWORD", valueFrom = "${local.secret_arn}:CAM_LOBBY_PASSWORD::" },
      ]
      portMappings = [{ containerPort = 9100 }]
      healthCheck = {
        command = ["CMD", "visionops-pipeline", "--healthcheck"]
        interval = 15, timeout = 5, retries = 3, startPeriod = 90
      }
      stopTimeout      = 30
      logConfiguration = { logDriver = "awslogs", options = merge(local.log_opts, { "awslogs-stream-prefix" = "pipeline" }) }
    },
  ])
}

resource "aws_ecs_service" "inference" {
  count           = var.gpu_shards
  name            = "inference-${count.index}"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.inference[count.index].arn
  desired_count   = 1
  # Replace-then-start would need 2 GPUs per shard; stop-then-start keeps cost at 1 GPU/shard.
  deployment_minimum_healthy_percent = 0
  deployment_maximum_percent         = 100
  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }
  capacity_provider_strategy {
    capacity_provider = aws_ecs_capacity_provider.gpu.name
    weight            = 1
  }
  network_configuration {
    subnets         = module.vpc.private_subnets
    security_groups = [aws_security_group.inference.id]
  }
  lifecycle { ignore_changes = [task_definition] } # CI owns image rollouts
}

# ------------------------------------------------------------------ API on Fargate behind ALB
resource "aws_ecs_task_definition" "api" {
  family                   = "${var.name}-${var.env}-api"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = 512
  memory                   = 1024
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.api_task.arn
  runtime_platform {
    cpu_architecture        = "ARM64"
    operating_system_family = "LINUX"
  }
  container_definitions = jsonencode([{
    name         = "api"
    image        = "${local.ecr["api"]}:${var.image_tag}"
    essential    = true
    portMappings = [{ containerPort = 8000 }]
    environment = [
      { name = "VISIONOPS_ENV", value = var.env },
      { name = "VISIONOPS_REDIS_URL", value = local.redis_url },
    ]
    secrets          = [{ name = "VISIONOPS_API_KEYS", valueFrom = "${local.secret_arn}:VISIONOPS_API_KEYS::" }]
    logConfiguration = { logDriver = "awslogs", options = merge(local.log_opts, { "awslogs-stream-prefix" = "api" }) }
  }])
}

resource "aws_ecs_service" "api" {
  name            = "api"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.api.arn
  desired_count   = var.api_desired_count
  launch_type     = "FARGATE"
  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }
  network_configuration {
    subnets         = module.vpc.private_subnets
    security_groups = [aws_security_group.api.id]
  }
  load_balancer {
    target_group_arn = aws_lb_target_group.api.arn
    container_name   = "api"
    container_port   = 8000
  }
  lifecycle { ignore_changes = [task_definition, desired_count] }
}

resource "aws_appautoscaling_target" "api" {
  service_namespace  = "ecs"
  resource_id        = "service/${aws_ecs_cluster.main.name}/${aws_ecs_service.api.name}"
  scalable_dimension = "ecs:service:DesiredCount"
  min_capacity       = var.api_desired_count
  max_capacity       = 8
}

resource "aws_appautoscaling_policy" "api_cpu" {
  name               = "api-cpu"
  policy_type        = "TargetTrackingScaling"
  service_namespace  = aws_appautoscaling_target.api.service_namespace
  resource_id        = aws_appautoscaling_target.api.resource_id
  scalable_dimension = aws_appautoscaling_target.api.scalable_dimension
  target_tracking_scaling_policy_configuration {
    target_value = 60
    predefined_metric_specification { predefined_metric_type = "ECSServiceAverageCPUUtilization" }
  }
}
