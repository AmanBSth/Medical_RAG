
import os
import argparse
from config import DEFAULT_STORAGE_PATH
from rag_system import MedicalRAGSystem


def run_index_folder(folder: str, storage_path: str):
    """Index all PDFs in a folder"""
    rag = MedicalRAGSystem(storage_path=storage_path)
    
    try:
        # Find all PDFs
        pdfs = [os.path.join(folder, f) for f in os.listdir(folder) 
                if f.lower().endswith('.pdf')]
        
        if not pdfs:
            print("No PDF files found in folder:", folder)
            return
        
        print(f"Found {len(pdfs)} PDF files to index\n")
        
        # Index each PDF
        for i, pdf in enumerate(pdfs, 1):
            print("="*80)
            print(f"[{i}/{len(pdfs)}] INDEXING: {os.path.basename(pdf)}")
            try:
                res = rag.add_paper(pdf)
                print(f"✓ Title: {res['title'][:200]}")
                print(f"✓ Chunks: {res['chunk_count']}, Tables: {res['table_count']}")
            except Exception as e:
                print(f"✗ Error: {e}")
        
        print("\n" + "="*80)
        print("Indexing complete!")
        
    finally:
        rag.close()


def run_interactive(storage_path: str):
    """Run interactive Q&A session"""
    rag = MedicalRAGSystem(storage_path=storage_path)
    
    try:
        print("=" * 80)
        print("MEDICAL RAG SYSTEM - Interactive Mode")
        print("=" * 80)
        
        # Get PDF paths
        print("\nEnter PDF file paths (one per line, empty line to finish):")
        pdf_paths = []
        while True:
            path = input("> ").strip()
            if not path:
                break
            pdf_paths.append(path)
        
        # Index PDFs
        if pdf_paths:
            print(f"\nIndexing {len(pdf_paths)} files...\n")
            for i, pdf_path in enumerate(pdf_paths, 1):
                if not os.path.isfile(pdf_path):
                    print(f"✗ [{i}] File not found: {pdf_path}")
                    continue
                
                print(f"[{i}/{len(pdf_paths)}] Indexing {os.path.basename(pdf_path)}...")
                try:
                    res = rag.add_paper(pdf_path)
                    print(f"  ✓ {res['title'][:100]}")
                    print(f"  ✓ Chunks: {res['chunk_count']}, Tables: {res['table_count']}")
                except Exception as e:
                    print(f"  ✗ Error: {e}")
        
        # Q&A loop
        print("\n" + "="*80)
        print("Ready for questions! Type 'exit' to quit, 'list' to see papers.")
        print("="*80 + "\n")
        
        while True:
            question = input("Question: ").strip()
            
            if not question:
                continue
            
            if question.lower() == "exit":
                print("Goodbye!")
                break
            
            if question.lower() == "list":
                papers = rag.list_papers()
                if not papers:
                    print("No papers indexed yet.\n")
                else:
                    print(f"\nIndexed Papers ({len(papers)}):")
                    for i, paper in enumerate(papers, 1):
                        print(f"{i}. {paper['title']}")
                        print(f"   Authors: {', '.join(paper['authors'][:3])}")
                        print(f"   Year: {paper['year']}\n")
                continue
            
            # Answer question
            print("\nSearching...")
            answer, results = rag.answer_question(question)
            
            print("\n" + "-"*80)
            print("ANSWER:")
            print("-"*80)
            print(answer)
            
            print("\n" + "-"*80)
            print("SOURCES:")
            print("-"*80)
            for i, r in enumerate(results, 1):
                print(f"{i}. {r['title']} - {r['section']} (score: {r['score']:.3f})")
            print()
    
    finally:
        rag.close()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Medical Research RAG System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode (index + Q&A)
  python cli.py
  
  # Index a folder
  python cli.py --mode index --folder /path/to/pdfs
  
  # Use custom storage location
  python cli.py --storage /path/to/storage
        """
    )
    
    parser.add_argument(
        '--mode', 
        choices=['index', 'interactive'], 
        default='interactive',
        help='Mode: index a folder or run interactive Q&A (default: interactive)'
    )
    
    parser.add_argument(
        '--folder', 
        type=str, 
        help='Folder containing PDFs to index (required for index mode)'
    )
    
    parser.add_argument(
        '--storage', 
        type=str, 
        default=DEFAULT_STORAGE_PATH,
        help=f'Path to Qdrant storage directory (default: {DEFAULT_STORAGE_PATH})'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'index':
        if not args.folder:
            parser.error("--folder is required when --mode is 'index'")
        if not os.path.isdir(args.folder):
            parser.error(f"Folder does not exist: {args.folder}")
        run_index_folder(args.folder, args.storage)
    else:
        run_interactive(args.storage)


if __name__ == "__main__":
    main()