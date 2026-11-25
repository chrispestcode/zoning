import os

from tqdm import tqdm

from aws.aws_session import AwsSession
from pipeline.parser import PdfParser


def processor_main():
    processor = PdfParser()
    corpus_dir = "/home/tchrisp/projects/modern_search/corpus/"
    i = 1
    for file in tqdm(os.listdir(corpus_dir), desc=f"Processing file {i} of {len(os.listdir(corpus_dir))}..."):
        processor.process_pdf( corpus_dir + file)
        i+=1
def aws_session():
    session = AwsSession(
        role_arn="arn:aws:iam::158179669543:role/s3-read-only",
        region_name="us-east-1")
    client = session.get_s3_client()
    bucket = client.list_buckets()[1]
    # object_aws = (client.get_object(bucket_name=bucket, object_name='11766-Provider-Networks-508.pdf'))
    # with open('/home/tchrisp/projects/modern_search/logs/11766-Provider-Networks-508123.pdf', 'wb') as f:
    #     f.write(object_aws)
if __name__ == "__main__":
    pass
    #main()