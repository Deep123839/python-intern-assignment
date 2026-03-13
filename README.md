# HelloBooks AI Assistant

This project is a simple AI-powered accounting assistant built using Python.
It uses Retrieval-Augmented Generation (RAG) to answer accounting-related questions from a local knowledge base.

## Features

* Reads accounting documents from a knowledge base
* Creates vector embeddings
* Uses FAISS for similarity search
* Generates answers using an LLM

## Tech Stack

* Python
* FAISS (Vector Database)
* OpenAI API
* dotenv

## Project Structure

hellobooks-ai-assistant
│
├── app.py
├── requirements.txt
├── Dockerfile
├── README.md
│
└── knowledge_base
├── bookkeeping.txt
├── invoices.txt
├── profit_loss.txt
├── balance_sheet.txt
└── cash_flow.txt

## Run the Project

Install dependencies:

pip install -r requirements.txt

Run the assistant:

python app.py
