import os

from dotenv import load_dotenv

load_dotenv()


def main():
    ollama_url = os.getenv("OLLAMA_URL")
    print(f"OLLAMA_URL: {ollama_url}")

if __name__ == "__main__":
    main()