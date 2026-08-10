#!/bin/bash
# Run script for the Dual-Mode Agentic RAG Chatbot

set -e

# Check for Groq API key
if [ -z "$GROQ_API_KEY" ]; then
    echo "⚠️  GROQ_API_KEY is not set."
    echo "   Get a free key at: https://console.groq.com"
    echo "   Then run: export GROQ_API_KEY=gsk_your_key"
    exit 1
fi

echo "✓  GROQ_API_KEY detected"
echo "📦 Installing dependencies..."
pip install -r requirements.txt -q

echo "🚀 Starting chatbot at http://localhost:8000"
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
