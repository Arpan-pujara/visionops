resource "aws_ecr_repository" "repos" {
  for_each             = toset(["api", "pipeline", "triton", "training"])
  name                 = "${var.name}/${each.key}"
  image_tag_mutability = "IMMUTABLE"
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_lifecycle_policy" "repos" {
  for_each   = aws_ecr_repository.repos
  repository = each.value.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1, description = "keep last 30 images",
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 30 },
      action       = { type = "expire" }
    }]
  })
}

resource "random_id" "suffix" { byte_length = 3 }

# Triton model repository (staging/ + production/ prefixes), site configs, event snapshots.
resource "aws_s3_bucket" "models" { bucket = "${var.name}-models-${random_id.suffix.hex}" }
resource "aws_s3_bucket" "snapshots" { bucket = "${var.name}-snapshots-${random_id.suffix.hex}" }
resource "aws_s3_bucket" "dvc" { bucket = "${var.name}-dvc-${random_id.suffix.hex}" }

resource "aws_s3_bucket_versioning" "models" {
  bucket = aws_s3_bucket.models.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_s3_bucket_lifecycle_configuration" "snapshots" {
  bucket = aws_s3_bucket.snapshots.id
  rule {
    id     = "expire-evidence"
    status = "Enabled"
    filter {}
    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }
    expiration { days = 90 }
  }
}

resource "aws_s3_bucket_public_access_block" "all" {
  for_each                = { models = aws_s3_bucket.models.id, snapshots = aws_s3_bucket.snapshots.id, dvc = aws_s3_bucket.dvc.id }
  bucket                  = each.value
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_elasticache_subnet_group" "redis" {
  name       = "${var.name}-redis"
  subnet_ids = module.vpc.private_subnets
}

resource "aws_elasticache_replication_group" "redis" {
  replication_group_id       = "${var.name}-${var.env}"
  description                = "VisionOps event streams"
  engine                     = "redis"
  engine_version             = "7.1"
  node_type                  = var.redis_node_type
  num_cache_clusters         = var.env == "prod" ? 2 : 1
  automatic_failover_enabled = var.env == "prod"
  subnet_group_name          = aws_elasticache_subnet_group.redis.name
  security_group_ids         = [aws_security_group.redis.id]
  at_rest_encryption_enabled = true
  transit_encryption_enabled = true
  snapshot_retention_limit   = 3
}

resource "aws_secretsmanager_secret" "app" {
  name        = "${var.name}/${var.env}/app"
  description = "RTSP credentials (CAM_*), API keys (VISIONOPS_API_KEYS). Set values out of band."
}
