from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from tempfile import NamedTemporaryFile
import os
import subprocess
import boto3
from botocore.exceptions import NoCredentialsError, ClientError
import uvicorn
import uuid
import socket 
import time
# from botocore.exceptions import NoCredentialsError, ClientError

# Initialize FastAPI app
app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust origins as needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# AWS S3 Configuration (Replace with your values)

BUCKET_NAME = "whilter-genpur"

s3_client = boto3.client("s3")


import socket


def check_checkpoint_contents(contents):
    if len(contents) < 4:
        return False
    items = ["config.json", "model.pth", "special_tokens.json", "tokenizer.tiktoken"]

    for item in items:
        if item not in contents:
            return False
    return True
    


def check_last_folder_and_download(s3_path, local_dir):
    """
    Check if the last folder in the S3 path exists locally. If not, traverse the S3 path,
    perform checks, and download the folder if valid.

    Args:
        s3_path (str): The S3 path (e.g., s3://bucket_name/folder1/folder2/target_folder/).
        local_dir (str): The relative local directory to check or download the folder to.
        checks_func (callable): A function that takes a folder path and performs checks.
                                Should return True if checks pass, False otherwise.

    Returns:
        str: Relative local path to the folder if successful.
    Raises:
        ValueError: If the checks fail or if the S3 path is invalid.
    """
    s3 = boto3.client("s3")
    
    # Extract folder name from S3 path
    if not s3_path.startswith("s3://"):
        raise ValueError("Invalid S3 path. It must start with 's3://'")
    
    # path_parts = s3_path[5:].split("/", 1)
    # if len(path_parts) < 2:
    #     raise ValueError("Invalid S3 path. It must include a bucket and a folder path.")
    
    # s3_bucket = path_parts[0]
    # s3_key_prefix = path_parts[1].rstrip("/")  # Remove trailing slash if present
    # last_folder = os.path.basename(s3_key_prefix)

    path_parts = s3_path.split("/")
    s3_bucket = path_parts[2]
    checkpoint_name = path_parts[-1]
    s3_key_prefix = "/".join(path_parts[3:])
    
    # Check if the folder exists locally
    local_folder_path = os.path.join(local_dir, checkpoint_name)
    if os.path.isdir(local_folder_path):
        print(f"Folder '{checkpoint_name}' already exists locally at '{local_folder_path}'.")
        return local_folder_path, True
    
    # Folder doesn't exist locally, traverse S3 path
    try:
        print(f"Checking S3 path: {s3_key_prefix}")
        # response = s3.list_objects_v2(Bucket=s3_bucket, Prefix=s3_key_prefix + "/")
        # if "Contents" not in response:
        #     raise ValueError(f"No objects found at S3 path: {s3_path}")

        contents = set()
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=s3_bucket, Prefix=s3_key_prefix):
            if "Contents" in page:
                for obj in page["Contents"]:
                    contents.add(obj["Key"])
        
        # Perform checks using the provided function
        if not check_checkpoint_contents(contents):
            raise ValueError(f"Checks failed for folder: {s3_key_prefix}")
        
        # Download the folder
        os.makedirs(local_folder_path, exist_ok=True)
        for obj in page["Contents"]:
            s3_key = obj["Key"]
            relative_path = os.path.relpath(s3_key, s3_key_prefix)
            local_file_path = os.path.join(local_folder_path, relative_path)
            os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
            print(f"Downloading {s3_key} to {local_file_path}")
            s3.download_file(s3_bucket, s3_key, local_file_path)
        
        print(f"Folder '{checkpoint_name}' downloaded to '{local_folder_path}'.")
        return local_folder_path, False
    except (NoCredentialsError, ClientError) as e:
        raise ValueError(f"Error accessing S3: {e}")

def is_port_in_use(port):
    """
    Check if a given port is in use.
    
    Args:
        port (int): The port number to check.
        
    Returns:
        bool: True if the port is in use, False otherwise.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except socket.error:
            return True
        return False
    
def run_api_server(port_number, llama_checkpoint_path):
    # Define the command to run
    command = [
        "python", "-m", "tools.api_server",
        "--listen", f"0.0.0.0:{port_number}",
        "--llama-checkpoint-path", llama_checkpoint_path,
        "--decoder-checkpoint-path", "checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth",
        "--decoder-config-name", "firefly_gan_vq"
    ]
    
    # Execute the command
    try:
        # subprocess.run(command, check=True)
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Server started on port {port_number} with Llama checkpoint: {llama_checkpoint_path}")
    except subprocess.CalledProcessError as e:
        print(f"Error occurred while starting the server: {e}")
    
MODELS = {
    "V1" : {"port" : 8080, "llama": "fish-speech-1.5"},
    "V2" : {"port" : 8081, "llama": "fish-speech-h_train_4-55k"},
}

# Endpoint to process text and reference audio
@app.post("/generate-audio/")
async def generate_audio(
    text: str = Form(...),
    reference_audio_s3: str = Form(...),
    reference_audio_text: str = Form(...),
    model : str = Form(...),
    checkpoint_path : str = Form(...)
):
    try:

       
        if not reference_audio_s3.startswith("s3://"):
            raise HTTPException(status_code=400, detail="Invalid S3 path format.")
        s3_path = reference_audio_s3[5:]
        bucket_name, key = s3_path.split("/", 1)

        # Download the reference audio from S3
        ref_audio_path = "reference_audio.wav"
           # Save the reference audio to a temporary fil
        try:
            s3_client.download_file(bucket_name, key, ref_audio_path)
        except NoCredentialsError:
            raise HTTPException(status_code=500, detail="S3 credentials not configured properly.")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Error downloading reference audio: {str(e)}")

        # Generate the output file path

        # Generate the output file path
        file_name = uuid.uuid4()
        gen_path= f"audios/output_{file_name}"
        output_path = f"audios/output_{file_name}.wav"


        # port = MODELS[model]["port"]
        # llama_model = f"checkpoints/{MODELS[model]['llama']}"
        llama_model, exists = check_last_folder_and_download(checkpoint_path, "checkpoints")
        server_url = f"http://127.0.0.1:{port}/v1/tts"
        use_port=0

        if not exists:
            for port in range(8500, 8601):
                if not is_port_in_use(port):
                    print(f"Model is not acive, starting model {llama_model} now on port {port}")
                    run_api_server(port,llama_model)
                    while not is_port_in_use(port):
                        print(f"Waiting for port {port} to be in use...")
                        time.sleep(1)
                use_port=port
                break
        else:
            pass
            

        # if not is_port_in_use(port):
        #     print(f"Model is not acive, starting model {llama_model} now on port {port}")
        #     run_api_server(port,llama_model)
        
       
        
        print("Port has started !")


        # Run the command to generate audio
        command = [
            "python", "-m", "tools.api_client",
            "--url", server_url,
            "--text", text,
            "--reference_audio", ref_audio_path,
            "--reference_text", reference_audio_text,
            "--streaming", "False",
            "--output", gen_path,
            "--format", "wav"
        ]
        subprocess.run(command, check=True)

        # Upload the generated file to S3
        s3_key = f"fish_speech_audios/{file_name}.wav"
        try:
            s3_client.upload_file(output_path, BUCKET_NAME, s3_key,ExtraArgs={"ContentType": "audio/wav"})
            s3_url = f"https://{BUCKET_NAME}.s3.ap-south-1.amazonaws.com/{s3_key}"
        except NoCredentialsError:
            raise HTTPException(status_code=500, detail="S3 credentials not configured properly.")

        # Clean up temporary files
        os.remove(ref_audio_path)
        os.remove(output_path)

        # Return the S3 URL
        return {"s3_url": s3_url}

    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"Error during audio generation: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

# Entry point for the server
if __name__ == "__main__":
    # Allow dynamic port configuration via environment variable or default to 8000
    # port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=8000)
