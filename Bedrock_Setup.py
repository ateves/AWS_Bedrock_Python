#!/usr/bin/env python3
"""
Important prerequisites (do these first):

Install boto3: pip install boto3

Configure AWS credentials/region (e.g. aws configure or environment variables) for an IAM identity that 
has Bedrock and SageMaker permissions (examples: bedrock:ListFoundationModels, bedrock:CreateMarketplaceModelEndpoint, 
bedrock-runtime:InvokeModel, plus appropriate SageMaker/IAM actions). See AWS Bedrock docs for required permissions.

bedrock_setup.py

Small utility to:
 - list available Bedrock foundation models
 - create a Bedrock Marketplace model endpoint (hosted on SageMaker)
 - invoke a Bedrock model (via bedrock-runtime)

Usage examples:
  python bedrock_setup.py list-models
  python bedrock_setup.py create-marketplace-endpoint --model-arn <MODEL_ARN> \
      --endpoint-name my-endpoint --instance-type ml.g5.xlarge --count 1 \
      --execution-role-arn arn:aws:iam::111122223333:role/sagemaker-exec-role
  python bedrock_setup.py invoke --model-id <model-id-or-arn> --prompt "Hello"
"""

import argparse
import json
import sys
import boto3
import botocore
from botocore.exceptions import ClientError


def list_foundation_models(region_name=None):
    client = boto3.client('bedrock', region_name=region_name)  # list-foundation-models
    try:
        paginator = client.get_paginator('list_foundation_models')
        print("Available Bedrock foundation models (paged):")
        for page in paginator.paginate():
            for m in page.get('modelSummaries', []):
                print(f"- {m.get('modelId')} | {m.get('modelArn')} | provider: {m.get('provider')}")
    except ClientError as e:
        print("Error listing foundation models:", e)
        sys.exit(1)


def create_marketplace_model_endpoint(model_arn, endpoint_name, instance_type,
                                      initial_count, execution_role_arn,
                                      region_name=None, subnet_ids=None, security_group_ids=None,
                                      accept_eula=True, tags=None):
    """
    Create a Bedrock marketplace model endpoint (hosted on SageMaker).
    See: create_marketplace_model_endpoint API docs for details.
    """
    client = boto3.client('bedrock', region_name=region_name)
    endpoint_config = {
        'sageMaker': {
            'initialInstanceCount': int(initial_count),
            'instanceType': instance_type,
            'executionRole': execution_role_arn
        }
    }

    # Optional VPC config
    if subnet_ids or security_group_ids:
        endpoint_config['sageMaker']['vpc'] = {
            'subnetIds': subnet_ids or [],
            'securityGroupIds': security_group_ids or []
        }

    # Optional KMS or other fields can be added as required.
    try:
        resp = client.create_marketplace_model_endpoint(
            modelSourceIdentifier=model_arn,
            endpointConfig=endpoint_config,
            acceptEula=accept_eula,
            endpointName=endpoint_name,
            tags=[{'key': k, 'value': v} for k, v in (tags or {}).items()]
        )
        print("Create marketplace endpoint response:")
        print(json.dumps(resp, default=str, indent=2))
        return resp
    except ClientError as e:
        print("Failed to create marketplace model endpoint:", e)
        sys.exit(1)


def invoke_model(model_id, prompt_json, region_name=None, accept="application/json", trace=False, guardrail=None, guardrail_version=None):
    """
    Invoke a model using the bedrock-runtime client.
    model_id: model ID or ARN (string)
    prompt_json: Python dict that will be JSON-encoded and sent as the body.
    """
    runtime = boto3.client('bedrock-runtime', region_name=region_name)
    body_bytes = json.dumps(prompt_json).encode('utf-8')
    kwargs = {
        'modelId': model_id,
        'body': body_bytes,
        'contentType': 'application/json',
        'accept': accept
    }
    if trace:
        kwargs['trace'] = 'true'
    if guardrail:
        kwargs['guardrailIdentifier'] = guardrail
        if guardrail_version:
            kwargs['guardrailVersion'] = guardrail_version

    try:
        resp = runtime.invoke_model(**kwargs)
        # response body is a streaming/binary body; decode if application/json
        body = resp.get('body')
        if body:
            # boto3 returns a streaming body (botocore.response.StreamingBody)
            out = body.read()
            try:
                parsed = json.loads(out)
                print(json.dumps(parsed, indent=2))
            except Exception:
                # if not JSON, print raw bytes/text
                print(out.decode('utf-8', errors='replace'))
        else:
            print("No body returned. Full response:")
            print(resp)
    except ClientError as e:
        print("Failed to invoke model:", e)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="AWS Bedrock helper")
    sub = parser.add_subparsers(dest='cmd', required=True)

    # list models
    sub_list = sub.add_parser('list-models', help='List Bedrock foundation models')
    sub_list.add_argument('--region', help='AWS region to use (optional)')

    # create marketplace endpoint
    sub_create = sub.add_parser('create-marketplace-endpoint', help='Create a marketplace model endpoint (SageMaker-hosted)')
    sub_create.add_argument('--model-arn', required=True, help='Marketplace model ARN (modelSourceIdentifier)')
    sub_create.add_argument('--endpoint-name', required=True, help='Unique endpoint name')
    sub_create.add_argument('--instance-type', required=True, help='EC2 instance type (e.g., ml.g5.xlarge)')
    sub_create.add_argument('--count', required=True, help='Initial instance count', type=int)
    sub_create.add_argument('--execution-role-arn', required=True, help='IAM role ARN for SageMaker to assume')
    sub_create.add_argument('--region', help='AWS region (optional)')
    sub_create.add_argument('--subnet-ids', nargs='*', help='VPC subnet ids (optional)')
    sub_create.add_argument('--security-group-ids', nargs='*', help='VPC security groups (optional)')
    sub_create.add_argument('--accept-eula', action='store_true', help='Accept model EULA')
    sub_create.add_argument('--tag', action='append', help='Tags as key=value', default=[])

    # invoke model
    sub_invoke = sub.add_parser('invoke', help='Invoke a Bedrock model (via bedrock-runtime)')
    sub_invoke.add_argument('--model-id', required=True, help='Model ID or ARN to invoke')
    sub_invoke.add_argument('--prompt', help='Simple text prompt (converted to model-specific JSON). If omitted, read from stdin')
    sub_invoke.add_argument('--region', help='AWS region (optional)')
    sub_invoke.add_argument('--raw-json', help='Provide full JSON body to send (overrides --prompt)')

    args = parser.parse_args()

    if args.cmd == 'list-models':
        list_foundation_models(region_name=args.region)

    elif args.cmd == 'create-marketplace-endpoint':
        tags = {}
        for t in args.tag:
            if '=' in t:
                k, v = t.split('=', 1)
                tags[k] = v
        if not args.accept_eula:
            print("IMPORTANT: You must accept the model EULA to deploy marketplace models. Use --accept-eula to confirm.")
            sys.exit(2)

        create_marketplace_model_endpoint(
            model_arn=args.model_arn,
            endpoint_name=args.endpoint_name,
            instance_type=args.instance_type,
            initial_count=args.count,
            execution_role_arn=args.execution_role_arn,
            region_name=args.region,
            subnet_ids=args.subnet_ids,
            security_group_ids=args.security_group_ids,
            accept_eula=True,
            tags=tags
        )

    elif args.cmd == 'invoke':
        # Build a minimal JSON body for common text models; exact schema varies by model.
        if args.raw_json:
            try:
                body = json.loads(args.raw_json)
            except json.JSONDecodeError:
                print("raw-json is not valid JSON.")
                sys.exit(2)
        else:
            prompt_text = args.prompt
            if not prompt_text:
                print("Reading prompt from stdin; press Ctrl+D (Unix) / Ctrl+Z (Windows) when done.")
                prompt_text = sys.stdin.read().strip()
            # NOTE: the exact "prompt" schema differs between models (see Bedrock docs). Adjust as needed.
            body = {"input": prompt_text}

        invoke_model(model_id=args.model_id, prompt_json=body, region_name=args.region)


if __name__ == '__main__':
    main()
