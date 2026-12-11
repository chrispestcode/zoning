import boto3
from dotenv import load_dotenv
from aws.aws_s3_client import AwsS3Client


class AwsSession:
    def __init__(
        self,
        role_arn: str,
        region_name: str,
        session_name: str = 'AwsSession',
    ):
        load_dotenv()
        sts_client = boto3.client('sts', region_name=region_name)

        response = sts_client.assume_role(
            RoleArn=role_arn,
            RoleSessionName=session_name,
        )

        credentials = response['Credentials']

        self._session = boto3.Session(
            aws_access_key_id=credentials['AccessKeyId'],
            aws_secret_access_key=credentials['SecretAccessKey'],
            aws_session_token=credentials['SessionToken'],
            region_name=region_name,
)

    def get_s3_client(self) -> AwsS3Client:
        return AwsS3Client(self._session.client('s3'))
