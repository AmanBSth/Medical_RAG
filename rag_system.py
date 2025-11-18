
import os
import hashlib
from typing import List, Dict, Optional
from datetime import datetime

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    EMBED_MODEL, COLLECTION, PAPER_INFO_COLLECTION, 
    VECTOR_SIZE, CHUNK_SIZE, CHUNK_OVERLAP, DEFAULT_TOP_K
)
from llm import OpenRouterLLM
from grobid_client import GrobidCloudClient


class MedicalRAGSystem:
    """Main RAG system for medical research papers"""
    
    def __init__(self, storage_path: str):
        self.storage_path = storage_path
        os.makedirs(storage_path, exist_ok=True)
        
        # Initialize components
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.qdrant = QdrantClient(path=storage_path)
        self.llm = OpenRouterLLM()
        self.grobid = GrobidCloudClient()
        
        self._setup_collections()
    
    def _setup_collections(self):
        """Create Qdrant collections if they don't exist"""
        collections = [col.name for col in self.qdrant.get_collections().collections]
        
        if COLLECTION not in collections:
            self.qdrant.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
            )
        
        if PAPER_INFO_COLLECTION not in collections:
            self.qdrant.create_collection(
                collection_name=PAPER_INFO_COLLECTION,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
            )
    
    def add_paper(self, pdf_path: str) -> Dict:
        # Extract metadata using Grobid
        metadata = self.grobid.extract_fulltext_metadata(pdf_path)
        
        # Generate unique paper ID
        paper_id = hashlib.md5(pdf_path.encode()).hexdigest()
        
        # Store paper metadata
        self._store_paper_metadata(paper_id, metadata, pdf_path)
        
        # Chunk and store content
        chunk_count = self._chunk_and_store(paper_id, metadata)
        
        return {
            'paper_id': paper_id,
            'title': metadata.get('title', ''),
            'authors': metadata.get('authors', []),
            'year': metadata.get('year', ''),
            'chunk_count': chunk_count,
            'table_count': len(metadata.get('tables', []))
        }
    
    def _store_paper_metadata(self, paper_id: str, metadata: Dict, pdf_path: str):
        """Store paper-level metadata in Qdrant"""
        # Build text for summary
        full_text = f"{metadata.get('abstract', '')}\n\n"
        for section in ['introduction', 'methods', 'results', 'discussion']:
            if metadata.get(section):
                full_text += f"{metadata[section][:1000]}\n\n"
        
        # Generate summary
        summary = self.llm.generate_summary(full_text)
        
        # Prepare paper info
        paper_info = {
            'paper_id': paper_id,
            'title': metadata.get('title', ''),
            'authors': metadata.get('authors', []),
            'year': metadata.get('year', ''),
            'abstract': metadata.get('abstract', ''),
            'summary': summary,
            'doi': metadata.get('doi', ''),
            'keywords': metadata.get('keywords', []),
            'journal': metadata.get('journal', ''),
            'file_path': pdf_path,
            'table_count': len(metadata.get('tables', [])),
            'figure_count': len(metadata.get('figures', [])),
            'added_date': datetime.now().isoformat()
        }
        
        # Create embedding for search
        search_text = f"{paper_info['title']} {paper_info['abstract']}"
        embedding = self.embedder.encode(search_text).tolist()
        
        # Store in Qdrant
        numeric_id = abs(hash(paper_id)) % (10**10)
        self.qdrant.upsert(
            collection_name=PAPER_INFO_COLLECTION,
            points=[PointStruct(
                id=numeric_id,
                vector=embedding,
                payload=paper_info
            )]
        )
    
    def _chunk_and_store(self, paper_id: str, metadata: Dict) -> int:
        """Chunk paper content and store in Qdrant"""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len
        )
        
        sections_to_process = {
            'introduction': metadata.get('introduction', ''),
            'methods': metadata.get('methods', ''),
            'results': metadata.get('results', ''),
            'discussion': metadata.get('discussion', ''),
            'conclusion': metadata.get('conclusion', '')
        }
        
        points = []
        chunk_id = 0
        
        # Process text sections
        for section_name, section_text in sections_to_process.items():
            if not section_text:
                continue
            
            chunks = splitter.split_text(section_text)
            for chunk in chunks:
                embedding = self.embedder.encode(chunk).tolist()
                point_id_str = f"{paper_id}_{chunk_id}"
                numeric_id = abs(hash(point_id_str)) % (10**10)
                
                points.append(PointStruct(
                    id=numeric_id,
                    vector=embedding,
                    payload={
                        'paper_id': paper_id,
                        'title': metadata.get('title', ''),
                        'section': section_name,
                        'type': 'text',
                        'text': chunk,
                        'chunk_index': chunk_id
                    }
                ))
                chunk_id += 1
        
        # Process tables
        for table in metadata.get('tables', []):
            table_text = f"Table: {table['title']}\n"
            if table['description']:
                table_text += f"Description: {table['description']}\n"
            table_text += f"Content:\n{table['content']}"
            
            embedding = self.embedder.encode(table_text).tolist()
            point_id_str = f"{paper_id}_table_{table['id']}"
            numeric_id = abs(hash(point_id_str)) % (10**10)
            
            points.append(PointStruct(
                id=numeric_id,
                vector=embedding,
                payload={
                    'paper_id': paper_id,
                    'title': metadata.get('title', ''),
                    'section': 'tables',
                    'type': 'table',
                    'table_id': table['id'],
                    'table_title': table['title'],
                    'text': table_text,
                    'chunk_index': chunk_id
                }
            ))
            chunk_id += 1
        
        # Store all points
        if points:
            self.qdrant.upsert(collection_name=COLLECTION, points=points)
        
        return len(points)
    
    def search(self, query: str, top_k: int = DEFAULT_TOP_K, 
               content_type: Optional[str] = None) -> List[Dict]:
        query_vector = self.embedder.encode(query).tolist()
        
        # Build filter if content type specified
        query_filter = None
        if content_type:
            query_filter = Filter(
                must=[FieldCondition(key="type", match=MatchValue(value=content_type))]
            )
        
        # Search
        results = self.qdrant.search(
            collection_name=COLLECTION,
            query_vector=query_vector,
            query_filter=query_filter,
            limit=top_k
        )
        
        # Format results
        return [
            {
                'text': r.payload['text'],
                'paper_id': r.payload['paper_id'],
                'title': r.payload['title'],
                'section': r.payload['section'],
                'type': r.payload.get('type', 'text'),
                'score': r.score
            }
            for r in results
        ]
    
    def answer_question(self, question: str, 
                       content_type: Optional[str] = None) -> tuple:
        # Search for relevant content
        results = self.search(question, top_k=5, content_type=content_type)
        
        if not results:
            return "❌ No relevant information found in the indexed papers.", []
        
        # Build context
        context_parts = []
        for r in results:
            source_type = f" ({r['type']})" if r['type'] != 'text' else ""
            context_parts.append(
                f"From '{r['title']}' ({r['section']}{source_type}):\n{r['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)
        
        # Generate answer
        answer = self.llm.answer_question(context, question)
        
        return answer, results
    
    def list_papers(self) -> List[Dict]:
        """List all indexed papers"""
        results = self.qdrant.scroll(
            collection_name=PAPER_INFO_COLLECTION,
            limit=100,
            with_payload=True,
            with_vectors=False
        )
        return [point.payload for point in results[0]]
    
    def close(self):
        try:
            self.qdrant.close()
        except:
            pass