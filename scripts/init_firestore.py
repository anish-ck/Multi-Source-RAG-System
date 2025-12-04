"""Initialize Firestore collections for the RAG system."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from storage.firestore_manager import FirestoreManager


def main():
    """Initialize Firestore collections."""
    print("Initializing Firestore collections...")
    
    try:
        firestore = FirestoreManager()
        firestore.initialize_collections()
        
        print("\n✅ Firestore collections initialized successfully!")
        print(f"   - {firestore.documents_collection}")
        print(f"   - {firestore.chunks_collection}")
        print(f"   - {firestore.embeddings_collection}")
        print(f"   - {firestore.metadata_collection}")
        
    except Exception as e:
        print(f"\n❌ Error initializing Firestore: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
