terraform {
  required_version = ">= 1.6"
  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 5.60" }
    random = { source = "hashicorp/random", version = "~> 3.6" }
  }
  # Remote state: create the bucket/table once, then `terraform init -backend-config=...`
  backend "s3" {
    key     = "visionops/terraform.tfstate"
    encrypt = true
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = "visionops", Environment = var.env, ManagedBy = "terraform" }
  }
}
