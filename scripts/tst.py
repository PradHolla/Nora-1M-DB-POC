# Add this to your script or run separately
import boto3
bedrock = boto3.client('bedrock', region_name='us-east-1')

# List and stop all running jobs
try:
    response = bedrock.list_model_invocation_jobs(statusEquals='InProgress')
    jobs = response.get('invocationJobSummaries', [])
    
    if not jobs:
        print("No running jobs found")
    
    for job in jobs:
        job_id = job['jobArn']
        try:
            bedrock.stop_model_invocation_job(jobIdentifier=job_id)
            print(f"✓ Stopped job: {job_id}")
        except Exception as e:
            print(f"Could not stop job {job_id}: {e}")
            
except Exception as e:
    print(f"Error listing jobs: {e}")
