import os
import re
import json
import time
import random
import base64
import cv2 as cv
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from google import genai
from google.genai import types
from openai import OpenAI
from dotenv import load_dotenv
    
class GeminiOpenRouter():
    def __init__(self):
        load_dotenv()
        api_key = os.getenv("OPENROUTER_API_KEY")
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        
        # Available models
        self.model = "google/gemma-3-27b-it:free"

        # Thinking level
        self.thinking_level = "minimal"
        # self.thinking_level = "low"
        # self.thinking_level = "medium"
        # self.thinking_level = "high"
        
    def prompt(self, msg):
        completion = self.client.chat.completions.create(
            # extra_headers={},
            extra_body={
                "provider": {
                "only": ["google-ai-studio"],      # Only use the 'google' slug
                "allow_fallbacks": False # Do not switch if Google is down
            }},
            model=self.model,
            reasoning_effort=self.thinking_level,
            messages=msg,
            # temperature=self.temperature,
        )
        return completion

    def load_img(self, img_path):
        with open(img_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
        
    def get_model_id(self):
        return self.model

    def rate_limited(self):
        return False


class Message_V1():
    def __init__(self):
        self.version_id = "1.0"
        self.system_prompt = [
            "You are a specialist in object segmentation. Please help identify all objects in each of the following images."
            "For each object in each image, identify the object name and location in the image. Express the location as a pixel coordinate (y, x) normalized to the 0-1000 range."
            "Output the result as a JSON in the following format:",
            "Example JSON result: {image_number: {object: object_description, coords: (y, x)}}.",
            "Critical Requirements:",
            "1. Ensure that all objects are identified correctly and the coordinate location is accurate.",
            "2. Ignore trivial objects in the scene (ex. chairs, tables, walls, curtains).",
            "3. Ensure that your output follows the specified JSON format.",
        ]
    
    def construct_msg(self, input):
        """
        For this message input should be a list of object names and images.
        """
        msg = [
            {
                "role": "system",
                "content": "\n".join(self.system_prompt)
            },
            {
                "role": "user",
                "content": []
            }
        ]

        for i, data in enumerate(input):
            msg[1]["content"].append({
                "type": "text",
                "text": f"\n\nImage number {i+1}:."
            })
            msg[1]["content"].append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{data[1]}"}
            })
        
        return msg
    
    def get_version_id(self):
        return self.version_id
    
    def post_process(self, img, pcd, response_json):
        pass

    def extract_json(self, response):
        # Get the raw string from the response object
        raw_text = response.choices[0].message.content.strip()
        raw_text = re.sub(r'\((\s*\d+\s*,\s*\d+\s*)\)', r'[\1]', raw_text)
        
        # 1. Try to parse the entire string as JSON immediately
        # (Handles your second example format)
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            pass

        # 2. If that fails, try to find content between ```json and ``` 
        # (Handles your first example format)
        markdown_match = re.search(r'```(?:json)?\s*(.*?)\s*```', raw_text, re.DOTALL)
        if markdown_match:
            try:
                return json.loads(markdown_match.group(1))
            except json.JSONDecodeError:
                pass

        # 3. Last ditch effort: Try to find anything between the first { and last }
        # (Handles cases where the model puts text before or after the JSON)
        braces_match = re.search(r'(\{.*\})', raw_text, re.DOTALL)
        if braces_match:
            try:
                return json.loads(braces_match.group(1))
            except json.JSONDecodeError:
                pass

        return None