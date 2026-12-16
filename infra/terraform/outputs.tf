output "api_url" { value = "http://${aws_lb.api.dns_name}" }
output "ecr_repositories" { value = local.ecr }
output "models_bucket" { value = aws_s3_bucket.models.bucket }
output "snapshots_bucket" { value = aws_s3_bucket.snapshots.bucket }
output "dvc_bucket" { value = aws_s3_bucket.dvc.bucket }
output "redis_url" {
  value     = local.redis_url
  sensitive = true
}
output "cluster_name" { value = aws_ecs_cluster.main.name }
output "github_deploy_role_arn" { value = aws_iam_role.github_deploy.arn }
output "app_secret_arn" { value = aws_secretsmanager_secret.app.arn }
