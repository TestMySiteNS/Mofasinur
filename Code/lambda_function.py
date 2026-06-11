import json
import boto3
import logging
import os
import subprocess

# Setup logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client('s3')

# YOLOv5 path (must be included in Lambda Layer or deployment package)
YOLO_PATH = "/opt/yolov5"   # Lambda Layer recommended

def lambda_handler(event, context):
    try:
        logger.info("Event received: %s", json.dumps(event))

        # 1. Get bucket and image name from S3 trigger
        bucket = event['Records'][0]['s3']['bucket']['name']
        key = event['Records'][0]['s3']['object']['key']

        logger.info(f"Processing image: {key} from bucket: {bucket}")

        # 2. Download image to /tmp (Lambda writable directory)
        download_path = f"/tmp/{os.path.basename(key)}"
        s3.download_file(bucket, key, download_path)

        # 3. Run YOLOv5 detection
        command = [
            "python3",
            f"{YOLO_PATH}/detect.py",
            "--weights",
            f"{YOLO_PATH}/yolov5s.pt",
            "--source",
            download_path,
            "--save-txt",
            "--project",
            "/tmp/output",
            "--name",
            "results",
            "--exist-ok"
        ]

        logger.info("Running YOLOv5...")
        result = subprocess.run(command, capture_output=True, text=True)

        logger.info(result.stdout)
        logger.error(result.stderr)

        # 4. Read detection labels
        labels_path = "/tmp/output/results/labels/" + os.path.basename(key).replace(".jpg", ".txt")

        detected_objects = []

        if os.path.exists(labels_path):
            with open(labels_path, "r") as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    class_id = parts[0]
                    detected_objects.append(class_id)

        logger.info(f"Detected objects: {detected_objects}")

        # 5. Save results back to S3
        output_key = f"results/{os.path.basename(key)}.json"

        output_data = {
            "image": key,
            "detected_objects": detected_objects
        }

        s3.put_object(
            Bucket=bucket,
            Key=output_key,
            Body=json.dumps(output_data),
            ContentType="application/json"
        )

        logger.info(f"Results saved to s3://{bucket}/{output_key}")

        return {
            "statusCode": 200,
            "body": json.dumps(output_data)
        }

    except Exception as e:
        logger.error("Error occurred: %s", str(e))

        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)})
        }