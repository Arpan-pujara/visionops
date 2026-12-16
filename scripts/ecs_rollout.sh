#!/usr/bin/env bash
# Point every VisionOps ECS service at images tagged $2 and wait until stable.
# Usage: scripts/ecs_rollout.sh <cluster> <image-tag>
set -euo pipefail
CLUSTER=$1; TAG=$2

services=$(aws ecs list-services --cluster "$CLUSTER" --query 'serviceArns[]' --output text)
for svc in $services; do
  td=$(aws ecs describe-services --cluster "$CLUSTER" --services "$svc" \
        --query 'services[0].taskDefinition' --output text)
  new=$(aws ecs describe-task-definition --task-definition "$td" --query taskDefinition \
    | jq --arg tag "$TAG" '
        .containerDefinitions |= map(.image |= sub(":[^:/]+$"; ":" + $tag))
        | del(.taskDefinitionArn, .revision, .status, .requiresAttributes, .compatibilities,
              .registeredAt, .registeredBy)')
  arn=$(aws ecs register-task-definition --cli-input-json "$new" \
        --query 'taskDefinition.taskDefinitionArn' --output text)
  echo "$(basename "$svc") -> $arn"
  aws ecs update-service --cluster "$CLUSTER" --service "$svc" --task-definition "$arn" >/dev/null
done
aws ecs wait services-stable --cluster "$CLUSTER" --services $services
echo "rollout complete: $TAG"
