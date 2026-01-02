"""Create IAM role for Bedrock batch inference"""
import boto3
import json

def create_batch_role():
    iam = boto3.client('iam')
    sts = boto3.client('sts')
    account_id = sts.get_caller_identity()['Account']
    
    role_name = 'BedrockBatchInferenceRole'
    
    # Trust policy
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "bedrock.amazonaws.com"},
            "Action": "sts:AssumeRole"
        }]
    }
    
    # Permissions policy
    permissions_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "s3:GetObject",
                    "s3:PutObject",
                    "s3:ListBucket"
                ],
                "Resource": [
                    f"arn:aws:s3:::bedrock-batch-{account_id}-*",
                    f"arn:aws:s3:::bedrock-batch-{account_id}-*/*"
                ]
            },
            {
                "Effect": "Allow",
                "Action": [
                    "bedrock:InvokeModel"
                ],
                "Resource": "*"
            }
        ]
    }
    
    try:
        # Create role
        response = iam.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description='Role for Bedrock batch inference jobs'
        )
        role_arn = response['Role']['Arn']
        print(f"Created role: {role_arn}")
        
        # Attach inline policy
        iam.put_role_policy(
            RoleName=role_name,
            PolicyName='BedrockBatchPolicy',
            PolicyDocument=json.dumps(permissions_policy)
        )
        print("Attached permissions policy")
        
        return role_arn
        
    except iam.exceptions.EntityAlreadyExistsException:
        response = iam.get_role(RoleName=role_name)
        role_arn = response['Role']['Arn']
        print(f" Role already exists: {role_arn}")
        return role_arn

if __name__ == "__main__":
    role_arn = create_batch_role()
    print(f"\nUse this ARN in batch jobs: {role_arn}")
