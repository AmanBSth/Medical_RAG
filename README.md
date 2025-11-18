# Medical Research RAG System

A modular Retrieval-Augmented Generation (RAG) system for medical research papers using Grobid, Qdrant, and OpenRouter.

## 📁 Project Structure

```
medical_rag/
├── config.py           # Configuration and constants
├── llm.py             # LLM wrapper (OpenRouter)
├── grobid_client.py   # PDF extraction using Grobid
├── rag_system.py      # Core RAG functionality
├── cli.py             # Command-line interface
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Edit `config.py` and add your OpenRouter API key:

```python
API_KEY = "your-api-key-here"
```

### 3. Run the System

**Interactive Mode** (Index PDFs + Q&A):
```bash
python cli.py
```

**Index a Folder**:
```bash
python cli.py --mode index --folder /path/to/pdfs
```

**Custom Storage Location**:
```bash
python cli.py --storage /custom/path/storage
```

## 📚 Module Breakdown

### `config.py`
- Contains all configuration constants
- API keys, model names, collection names
- Easy to modify without touching core code

### `llm.py`
- Wrapper for OpenRouter API
- Methods: `generate_summary()`, `answer_question()`
- Handles all LLM interactions

### `grobid_client.py`
- PDF extraction using Grobid cloud service
- Extracts: title, authors, abstract, sections, tables, figures
- XML parsing and metadata extraction

### `rag_system.py`
- Core RAG functionality
- Methods:
  - `add_paper()` - Index a PDF
  - `search()` - Semantic search
  - `answer_question()` - RAG-based Q&A
  - `list_papers()` - List indexed papers

### `cli.py`
- Command-line interface
- Two modes: `index` and `interactive`
- Handles user input and output formatting

## 🔧 Usage Examples

### As a Module

```python
from rag_system import MedicalRAGSystem

# Initialize
rag = MedicalRAGSystem(storage_path="./storage")

# Index a paper
result = rag.add_paper("paper.pdf")
print(f"Indexed: {result['title']}")

# Ask questions
answer, sources = rag.answer_question("What are the main findings?")
print(answer)

# Close
rag.close()
```

### CLI Commands

```bash
# Interactive mode with custom storage
python cli.py --storage ./my_storage

# Index all PDFs in a folder
python cli.py --mode index --folder ./research_papers

# Help
python cli.py --help
```

## 🎯 Features

- ✅ **Modular Design**: Each component in its own file
- ✅ **PDF Extraction**: Automatic extraction using Grobid
- ✅ **Table Support**: Extracts and indexes tables
- ✅ **Semantic Search**: Vector-based search with Qdrant
- ✅ **RAG Q&A**: Context-aware answers with citations
- ✅ **CLI Interface**: Easy command-line usage
- ✅ **Persistent Storage**: Qdrant local storage

## 📝 Extending the System

### Add a New LLM Provider

Edit `llm.py` and create a new class:

```python
class AnthropicLLM:
    def __init__(self, api_key):
        # Initialize
        pass
    
    def _call(self, messages):
        # Implementation
        pass
```

### Add New Extraction Features

Edit `grobid_client.py` and add new extraction methods:

```python
def _extract_equations(self, root: ET.Element) -> List[str]:
    # Custom extraction logic
    pass
```

### Customize Chunking Strategy

Edit `rag_system.py` in the `_chunk_and_store()` method to modify how text is chunked.

## 🔒 Security Note

⚠️ **Never commit your API keys!** 

Consider using environment variables:

```python
# In config.py
import os
API_KEY = os.getenv("OPENROUTER_API_KEY", "default-key")
```

## 🐛 Troubleshooting

**File paths with spaces not working?**
- Use quotes: `"C:\Path With Spaces\file.pdf"`
- Or use the one-per-line input method in interactive mode

**Grobid service unavailable?**
- The cloud service at `https://kermitt2-grobid.hf.space` might be down
- Consider running your own Grobid instance

**Out of memory errors?**
- Reduce `CHUNK_SIZE` in `config.py`
- Process fewer PDFs at once

## 📄 License

MIT License - Feel free to use and modify!