variable "region" {
  type    = string
  default = "ap-south-1" # Mumbai
}
variable "env" {
  type    = string
  default = "prod"
}
variable "name" {
  type    = string
  default = "visionops"
}
variable "vpc_cidr" {
  type    = string
  default = "10.40.0.0/16"
}

# GPU fleet
variable "gpu_instance_type" {
  type        = string
  default     = "g5.xlarge" # 1x A10G (sm_86). Engines must be built on the same GPU family.
  description = "Instance type for Triton + pipeline tasks"
}
variable "gpu_shards" {
  type        = number
  default     = 2
  description = "Number of inference tasks (one GPU each). Cameras are hash-sharded across them."
}

variable "image_tag" {
  type    = string
  default = "latest"
}
variable "api_desired_count" {
  type    = number
  default = 2
}
variable "redis_node_type" {
  type    = string
  default = "cache.t4g.small"
}
variable "alarm_email" {
  type    = string
  default = ""
}
variable "certificate_arn" {
  type        = string
  default     = ""
  description = "ACM cert for the ALB HTTPS listener. Empty = HTTP only (dev)."
}
