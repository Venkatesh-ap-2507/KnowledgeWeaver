import streamlit as st
import os
import tempfile
import uuid
import json
import datetime
import networkx as nx
from datetime import datetime
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader, UnstructuredWordDocumentLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores.neo4j_vector import Neo4jVector
from langchain_core.documents import Document
from neo4j.exceptions import ClientError
from neo4j import GraphDatabase
import base64

# Try to import pyvis for graph visualization
try:
    from pyvis.network import Network
    PYVIS_IMPORT_SUCCESS = True
except ImportError:
    PYVIS_IMPORT_SUCCESS = False
    Network = None

# Import authentication utilities
from utils.auth_utils import (
    initialize_auth_state, get_current_user, create_initial_admin,
    logout_user
)
from utils.auth_components import render_auth_page

# Import knowledge graph utilities
from knowledge_graph import (
    extract_entities_from_text,
    store_triples_in_neo4j,
    display_document_graph,
    display_query_graph,
    display_answer_graph,
    extract_keywords,
    check_neo4j_connection
)

# Import question analyzer
from question_analyzer import analyze_question, get_question_type_description

# Try to import image processing libraries, but make them optional
IMAGE_SUPPORT = False
try:
    from PIL import Image
    IMAGE_SUPPORT = True
except ImportError:
    pass

# Define embedding model options
EMBEDDING_MODELS = {
    "text-embedding-3-small": {
        "name": "OpenAI text-embedding-3-small",
        "dimensions": 1536,
        "supports_multimodal": False,
        "description": "Efficient text embedding model with 1536 dimensions"
    },
    "text-embedding-3-large": {
        "name": "OpenAI text-embedding-3-large",
        "dimensions": 3072,
        "supports_multimodal": False,
        "description": "High-performance text embedding model with 3072 dimensions"
    },
    "text-embedding-ada-002": {
        "name": "OpenAI text-embedding-ada-002 (Legacy)",
        "dimensions": 1536,
        "supports_multimodal": False,
        "description": "Legacy text embedding model with 1536 dimensions"
    }
}

# Custom multimodal embedding class for handling images
class MultimodalEmbeddings(OpenAIEmbeddings):
    """Custom embedding class that handles both text and images"""

    def embed_documents(self, texts):
        """Generate embeddings for a list of documents, with support for image data in metadata"""
        # Process each document to check for image data in metadata
        processed_texts = []

        for text in texts:
            # Check if this is a Document object with image metadata
            if hasattr(text, 'metadata') and text.metadata.get('is_image') and text.metadata.get('image_base64'):
                # This is an image document, use the image data for embedding
                processed_texts.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/{text.metadata.get('format', 'jpeg').lower()};base64,{text.metadata['image_base64']}"
                    }
                })
            else:
                # Regular text document
                if hasattr(text, 'page_content'):
                    processed_texts.append(text.page_content)
                else:
                    processed_texts.append(text)

        # Call the parent class's embed_documents method with the processed texts
        return super().embed_documents(processed_texts)

# Function to get image base64 encoding for multimodal embeddings
def get_image_base64(image_path):
    """Convert an image to base64 encoding for use with multimodal embeddings"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

# Function to check and fix Neo4j database before creating a new index
def check_and_fix_neo4j_database(url, username, password):
    """Check Neo4j database for existing vector index and clean up if needed"""
    try:
        # Connect to Neo4j
        driver = GraphDatabase.driver(url, auth=(username, password))

        # Check if vector index exists and get its dimension
        with driver.session() as session:
            # Check if the vector index exists
            index_result = session.run("""
                SHOW INDEXES YIELD name, type, labelsOrTypes, properties, options
                WHERE name = 'vector'
                RETURN name, options
            """)

            index_data = index_result.single()
            if index_data:
                show_status("Found existing vector index in Neo4j", "info")
                # Get the dimension of the existing index if available
                try:
                    index_options = index_data["options"]
                    if "indexConfig" in index_options and "vector.dimensions" in index_options["indexConfig"]:
                        existing_dimension = index_options["indexConfig"]["vector.dimensions"]
                        show_status(f"Existing vector index has dimension: {existing_dimension}", "info")
                        return {"exists": True, "dimension": existing_dimension}
                except Exception as e:
                    show_status(f"Could not determine existing index dimension: {e}", "warning")

            return {"exists": False}
    except Exception as e:
        show_status(f"Error checking Neo4j database: {e}", "error")
        return {"exists": False, "error": str(e)}
    finally:
        if 'driver' in locals():
            driver.close()

# Set page config (must be the first Streamlit command)
st.set_page_config(page_title="KnowledgeWeaver", layout="wide")

# Load environment variables
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
neo4j_url = os.getenv("NEO4J_URI")  # Using NEO4J_URI from .env file
neo4j_user = os.getenv("NEO4J_USER")
neo4j_password = os.getenv("NEO4J_PASSWORD")

# Initialize authentication state
initialize_auth_state()

# Create initial admin user if no users exist
create_initial_admin(neo4j_url, neo4j_user, neo4j_password)

# Initialize session state for chat history if it doesn't exist
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Initialize session state for filters
if 'filters' not in st.session_state:
    st.session_state.filters = {
        'file_type': [],
        'file_name': [],
        'upload_date': []
    }

# Initialize session state for graph cache
if 'graph_cache' not in st.session_state:
    st.session_state.graph_cache = {}

# Initialize session state for debug mode
if 'debug_mode' not in st.session_state:
    st.session_state.debug_mode = False

# Initialize session state for current file ID and keywords
if 'current_file_id' not in st.session_state:
    st.session_state.current_file_id = None
if 'current_keywords' not in st.session_state:
    st.session_state.current_keywords = None

# Check Neo4j connection for knowledge graph
NEO4J_AVAILABLE = check_neo4j_connection()
PYVIS_AVAILABLE = True  # We'll assume PyVis is available since we're using our custom module

# Initialize auth popup state
if 'show_auth_popup' not in st.session_state:
    st.session_state.show_auth_popup = False

if 'auth_popup_mode' not in st.session_state:
    st.session_state.auth_popup_mode = "login"

# Handle JavaScript messages
if st.query_params.get("auth") == ["login"]:
    st.session_state.show_auth_popup = True
    st.session_state.auth_popup_mode = "login"
    # Clear the query parameter
    st.query_params.clear()
    st.rerun()
elif st.query_params.get("auth") == ["signup"]:
    st.session_state.show_auth_popup = True
    st.session_state.auth_popup_mode = "signup"
    # Clear the query parameter
    st.query_params.clear()
    st.rerun()

# Function to check if entities exist for a file
def check_entities_exist(file_id):
    """
    Check if entities exist for a given file_id

    Args:
        file_id: Unique ID for the file

    Returns:
        Tuple of (exists, message)
    """
    try:
        driver = GraphDatabase.driver(neo4j_url, auth=(neo4j_user, neo4j_password))
        with driver.session() as session:
            # Check if any entities exist for this file_id
            result = session.run(
                """
                MATCH (e:Entity {file_id: $file_id})
                RETURN count(e) AS entity_count
                """,
                file_id=file_id
            )

            record = result.single()
            entity_count = record["entity_count"] if record else 0

            # Check if any relationships exist
            result = session.run(
                """
                MATCH (a:Entity {file_id: $file_id})-[r:RELATION]->(:Entity {file_id: $file_id})
                RETURN count(r) AS relation_count
                """,
                file_id=file_id
            )

            record = result.single()
            relation_count = record["relation_count"] if record else 0

        driver.close()

        if entity_count == 0:
            return False, f"No entities found for file_id: {file_id}"
        elif relation_count == 0:
            return True, f"Found {entity_count} entities but no relationships for file_id: {file_id}"
        else:
            return True, f"Found {entity_count} entities and {relation_count} relationships for file_id: {file_id}"
    except Exception as e:
        return False, f"Error checking entities: {str(e)}"

# Function to generate and cache document knowledge graph
def generate_document_graph(file_id, progress_status=None):
    """
    Generate and cache a full document knowledge graph

    Args:
        file_id: Unique ID for the file
        progress_status: Optional Streamlit status element for progress updates

    Returns:
        True if successful, False otherwise
    """
    if not Network:
        return False

    try:
        # Check if we already have this graph in cache
        cache_key = f"full_graph_{file_id}"
        if cache_key in st.session_state.graph_cache:
            return True

        if progress_status:
            progress_status.markdown(f"<div class='status-box info-box'>⏳ Generating knowledge graph for document...</div>", unsafe_allow_html=True)

        # Check if entities exist for this file_id
        entities_exist, _ = check_entities_exist(file_id)

        if not entities_exist:
            if progress_status:
                progress_status.markdown(f"<div class='status-box warning-box'>⚠️ No entities found for document. Knowledge graph cannot be generated.</div>", unsafe_allow_html=True)
            return False

        # Generate the graph
        G = nx.DiGraph()

        try:
            driver = GraphDatabase.driver(neo4j_url, auth=(neo4j_user, neo4j_password))
            with driver.session() as session:
                # Get all relationships for this document
                query = """
                MATCH (a:Entity {file_id: $file_id})-[r:RELATION]->(b:Entity {file_id: $file_id})
                RETURN a.name AS from, r.type AS rel, b.name AS to
                LIMIT 200
                """

                result = session.run(query, {"file_id": file_id})

                # Build the graph
                for record in result:
                    G.add_node(record["from"])
                    G.add_node(record["to"])
                    G.add_edge(record["from"], record["to"], label=record["rel"])
            driver.close()
        except Exception as e:
            if progress_status:
                progress_status.markdown(f"<div class='status-box error-box'>❌ Error querying Neo4j: {e}</div>", unsafe_allow_html=True)
            return False

        if not G.nodes():
            if progress_status:
                progress_status.markdown(f"<div class='status-box warning-box'>⚠️ No relationships found for document.</div>", unsafe_allow_html=True)
            return False

        # Create visualization
        net = Network(height="400px", width="100%", directed=True, notebook=False)
        net.from_nx(G)

        # Optimized physics options
        net.set_options("""
        {
          "physics": {
            "barnesHut": {
              "gravitationalConstant": -2000,
              "centralGravity": 0.1,
              "springLength": 95,
              "springConstant": 0.04
            },
            "solver": "barnesHut",
            "stabilization": {
              "enabled": true,
              "iterations": 50
            }
          },
          "edges": {
            "color": {
              "inherit": true
            },
            "smooth": {
              "enabled": true,
              "type": "dynamic"
            }
          },
          "interaction": {
            "navigationButtons": true,
            "keyboard": true
          }
        }
        """)

        # Save and get HTML content
        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
        net.save_graph(tmp_file.name)
        with open(tmp_file.name, "r", encoding="utf-8") as f:
            html_content = f.read()

        # Cache the graph
        st.session_state.graph_cache[cache_key] = html_content

        if progress_status:
            progress_status.markdown(f"<div class='status-box success-box'>✅ Knowledge graph generated and cached successfully</div>", unsafe_allow_html=True)

        return True

    except Exception as e:
        if progress_status:
            progress_status.markdown(f"<div class='status-box error-box'>❌ Error generating knowledge graph: {e}</div>", unsafe_allow_html=True)
        return False

# Function to process documents and extract entities efficiently
def process_document(file_path, file_name, file_type, file_id, upload_date, progress_status=None):
    """
    Process a document file, extract content, and generate entities for knowledge graph

    Args:
        file_path: Path to the temporary file
        file_name: Original filename
        file_type: File type (pdf, docx, jpg, png)
        file_id: Unique ID for the file
        upload_date: Date of upload
        progress_status: Optional Streamlit status element for progress updates

    Returns:
        List of Document objects with extracted content
    """
    documents = []

    try:
        # Update progress if status element provided
        if progress_status:
            progress_status.markdown(f"<div class='status-box info-box'>⏳ Processing {file_name}...</div>", unsafe_allow_html=True)

        # Process different file types
        if file_type == "pdf":
            if progress_status:
                progress_status.markdown(f"<div class='status-box info-box'>⏳ Extracting content from PDF: {file_name}...</div>", unsafe_allow_html=True)
            loader = PyMuPDFLoader(file_path)
            documents = loader.load()
            if progress_status:
                progress_status.markdown(f"<div class='status-box success-box'>✅ Extracted {len(documents)} pages from PDF</div>", unsafe_allow_html=True)

        elif file_type == "docx":
            if progress_status:
                progress_status.markdown(f"<div class='status-box info-box'>⏳ Extracting content from Word document: {file_name}...</div>", unsafe_allow_html=True)
            loader = UnstructuredWordDocumentLoader(file_path)
            documents = loader.load()
            if progress_status:
                progress_status.markdown(f"<div class='status-box success-box'>✅ Extracted content from Word document</div>", unsafe_allow_html=True)

        elif file_type in ["jpg", "png"] and IMAGE_SUPPORT:
            if progress_status:
                progress_status.markdown(f"<div class='status-box info-box'>⏳ Processing image: {file_name}...</div>", unsafe_allow_html=True)
            try:
                img = Image.open(file_path)
                # Extract basic image information
                width, height = img.size
                format_info = img.format
                mode = img.mode

                # Create a simple text description of the image
                image_text = f"Image information:\nFormat: {format_info}\nSize: {width}x{height}\nMode: {mode}"

                # Get base64 encoding of the image for multimodal embeddings
                try:
                    image_base64 = get_image_base64(file_path)
                    # Store the base64 encoding in metadata for multimodal embeddings
                    image_metadata = {
                        "source": file_name,
                        "image_base64": image_base64,
                        "is_image": True,
                        "width": width,
                        "height": height,
                        "format": format_info,
                        "mode": mode
                    }
                except Exception as base64_error:
                    if progress_status:
                        progress_status.markdown(f"<div class='status-box warning-box'>⚠️ Could not create base64 encoding for image: {base64_error}</div>", unsafe_allow_html=True)
                    image_metadata = {"source": file_name, "is_image": True}

                # Create a document with the image information
                documents = [Document(page_content=image_text, metadata=image_metadata)]
                if progress_status:
                    progress_status.markdown(f"<div class='status-box success-box'>✅ Extracted metadata from image</div>", unsafe_allow_html=True)
            except Exception as img_error:
                if progress_status:
                    progress_status.markdown(f"<div class='status-box error-box'>❌ Error processing image: {img_error}</div>", unsafe_allow_html=True)
                raise img_error
        else:
            if file_type in ["jpg", "png"] and not IMAGE_SUPPORT:
                if progress_status:
                    progress_status.markdown(f"<div class='status-box warning-box'>⚠️ Image support is not available. PIL library is required for image processing.</div>", unsafe_allow_html=True)
            else:
                if progress_status:
                    progress_status.markdown(f"<div class='status-box error-box'>❌ Unsupported file type: {file_type}</div>", unsafe_allow_html=True)
            return []

        # Add metadata to documents
        for doc in documents:
            doc.metadata["file_id"] = file_id
            doc.metadata["file_name"] = file_name
            doc.metadata["file_type"] = file_type
            doc.metadata["upload_date"] = upload_date

            # If source is not set, set it
            if "source" not in doc.metadata:
                doc.metadata["source"] = file_name

        # Extract entities and build knowledge graph during document processing
        # This is now done during upload rather than during question answering
        if NEO4J_AVAILABLE and not st.session_state.get('debug_mode', False):
            if progress_status:
                progress_status.markdown(f"<div class='status-box info-box'>⏳ Extracting entities for knowledge graph...</div>", unsafe_allow_html=True)

            entity_count = 0
            for doc in documents:
                # Get text content
                text_content = doc.page_content

                # Extract entities
                triples = extract_entities_from_text(text_content, file_id)

                # Store in Neo4j
                if triples:
                    success = store_triples_in_neo4j(triples, file_id)
                    if success:
                        entity_count += len(triples)

            if entity_count > 0 and progress_status:
                progress_status.markdown(f"<div class='status-box success-box'>✅ Extracted and stored {entity_count} relationships for knowledge graph</div>", unsafe_allow_html=True)

                # Generate and cache the document knowledge graph
                generate_document_graph(file_id, progress_status)

        return documents

    except Exception as e:
        if progress_status:
            progress_status.markdown(f"<div class='status-box error-box'>❌ Error processing {file_name}: {e}</div>", unsafe_allow_html=True)
        raise e

# Function to create vector store with proper error handling
def create_vector_store(docs, embeddings, neo4j_url, neo4j_user, neo4j_password, recreate_index=False, progress_status=None):
    """
    Create a vector store in Neo4j with proper error handling

    Args:
        docs: List of documents to store
        embeddings: Embedding model to use
        neo4j_url: Neo4j database URL
        neo4j_user: Neo4j username
        neo4j_password: Neo4j password
        recreate_index: Whether to recreate the index if it exists
        progress_status: Optional Streamlit status element for progress updates

    Returns:
        Neo4jVector object if successful, None otherwise
    """
    try:
        if progress_status:
            progress_status.markdown(f"<div class='status-box info-box'>⏳ Creating vector embeddings for {len(docs)} document chunks...</div>", unsafe_allow_html=True)

        # If we need to recreate the index, handle it manually
        if recreate_index:
            # First create the vector store without documents
            vector_index = Neo4jVector(
                embedding=embeddings,
                url=neo4j_url,
                username=neo4j_user,
                password=neo4j_password,
                index_name="vector",
                node_label="Document",
                # Set the text key to match what will be used for documents
                text_node_property="text",
                embedding_node_property="embedding"
            )

            # Then add documents in batches for better performance
            batch_size = 10
            for i in range(0, len(docs), batch_size):
                batch = docs[i:i+batch_size]
                if progress_status and i % 20 == 0:  # Update status every 20 batches
                    progress_status.markdown(f"<div class='status-box info-box'>⏳ Adding documents {i+1}-{min(i+batch_size, len(docs))}/{len(docs)} to Neo4j...</div>", unsafe_allow_html=True)
                vector_index.add_documents(batch)
        else:
            # Standard approach when no recreation is needed
            vector_index = Neo4jVector.from_documents(
                documents=docs,
                embedding=embeddings,
                url=neo4j_url,
                username=neo4j_user,
                password=neo4j_password,
                index_name="vector",
                node_label="Document"
            )

        if progress_status:
            progress_status.markdown(f"<div class='status-box success-box'>✅ Successfully created vector embeddings for {len(docs)} document chunks</div>", unsafe_allow_html=True)

        return vector_index

    except (ClientError, ValueError) as e:
        error_message = str(e)
        # Check for various dimension mismatch error patterns
        if ("dimension mismatch" in error_message.lower() or
            "dimensions do not match" in error_message.lower() or
            "index with name vector already exists" in error_message.lower()):

            if progress_status:
                progress_status.markdown(f"<div class='status-box warning-box'>⚠️ Detected dimension mismatch in vector index. Attempting to fix...</div>", unsafe_allow_html=True)

            try:
                # Delete the existing vector index
                if progress_status:
                    progress_status.markdown(f"<div class='status-box info-box'>⏳ Deleting existing vector index...</div>", unsafe_allow_html=True)

                try:
                    Neo4jVector.delete_index(
                        url=neo4j_url,
                        username=neo4j_user,
                        password=neo4j_password,
                        index_name="vector"
                    )
                    if progress_status:
                        progress_status.markdown(f"<div class='status-box success-box'>✅ Successfully deleted existing vector index</div>", unsafe_allow_html=True)
                except Exception as delete_error:
                    if progress_status:
                        progress_status.markdown(f"<div class='status-box warning-box'>⚠️ Error deleting index: {delete_error}. Attempting to continue anyway...</div>", unsafe_allow_html=True)

                    # Try to execute a direct Cypher query to drop the index
                    try:
                        driver = GraphDatabase.driver(neo4j_url, auth=(neo4j_user, neo4j_password))
                        with driver.session() as session:
                            # Drop the vector index if it exists
                            session.run("DROP INDEX vector IF EXISTS")
                            # Also clean up any existing Document nodes to avoid conflicts
                            session.run("MATCH (d:Document) DETACH DELETE d")
                        driver.close()
                        if progress_status:
                            progress_status.markdown(f"<div class='status-box success-box'>✅ Successfully cleaned up database using direct queries</div>", unsafe_allow_html=True)
                    except Exception as cypher_error:
                        if progress_status:
                            progress_status.markdown(f"<div class='status-box error-box'>❌ Error executing direct Cypher cleanup: {cypher_error}</div>", unsafe_allow_html=True)
                        raise cypher_error

                # Recursively call this function with recreate_index=True
                return create_vector_store(docs, embeddings, neo4j_url, neo4j_user, neo4j_password, True, progress_status)

            except Exception as inner_e:
                if progress_status:
                    progress_status.markdown(f"<div class='status-box error-box'>❌ Failed to fix vector index: {inner_e}</div>", unsafe_allow_html=True)
                raise inner_e
        else:
            if progress_status:
                progress_status.markdown(f"<div class='status-box error-box'>❌ Error creating vector index: {e}</div>", unsafe_allow_html=True)
            raise e
    except Exception as e:
        if progress_status:
            progress_status.markdown(f"<div class='status-box error-box'>❌ Unexpected error during vector processing: {e}</div>", unsafe_allow_html=True)
        raise e

# Function to update available filters
def update_available_filters(file_types, file_names, upload_dates):
    """
    Update available filters in session state

    Args:
        file_types: List of file types to add
        file_names: List of file names to add
        upload_dates: List of upload dates to add
    """
    # Initialize filter lists if they don't exist
    if 'all_file_types' not in st.session_state:
        st.session_state.all_file_types = []
    if 'all_file_names' not in st.session_state:
        st.session_state.all_file_names = []
    if 'all_upload_dates' not in st.session_state:
        st.session_state.all_upload_dates = []

    # Add new values to lists if they don't already exist
    for file_type in file_types:
        if file_type not in st.session_state.all_file_types:
            st.session_state.all_file_types.append(file_type)

    for file_name in file_names:
        if file_name not in st.session_state.all_file_names:
            st.session_state.all_file_names.append(file_name)

    for upload_date in upload_dates:
        if upload_date not in st.session_state.all_upload_dates:
            st.session_state.all_upload_dates.append(upload_date)

# Function to load chat history from disk
def load_chat_history():
    try:
        if os.path.exists('chat_history.json'):
            with open('chat_history.json', 'r') as f:
                return json.load(f)
        return []
    except Exception as e:
        st.error(f"Error loading chat history: {e}")
        return []

# Function to save chat history to disk
def save_chat_history(history):
    try:
        with open('chat_history.json', 'w') as f:
            json.dump(history, f)
    except Exception as e:
        st.error(f"Error saving chat history: {e}")

# Load chat history from disk if not already in session state
if len(st.session_state.chat_history) == 0:
    st.session_state.chat_history = load_chat_history()

# App UI

# Custom CSS for better spacing and readability
st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stButton button {
        width: 100%;
    }
    .status-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #d1e7dd;
        color: #0f5132;
    }
    .warning-box {
        background-color: #fff3cd;
        color: #856404;
    }
    .error-box {
        background-color: #f8d7da;
        color: #842029;
    }
    .info-box {
        background-color: #cff4fc;
        color: #055160;
    }
</style>
""", unsafe_allow_html=True)

# Custom status message functions
def show_status(message, status_type="info"):
    """Display a styled status message

    Args:
        message: The message to display
        status_type: One of 'success', 'info', 'warning', or 'error'
    """
    if status_type == "success":
        st.markdown(f"<div class='status-box success-box'>✅ {message}</div>", unsafe_allow_html=True)
    elif status_type == "warning":
        st.markdown(f"<div class='status-box warning-box'>⚠️ {message}</div>", unsafe_allow_html=True)
    elif status_type == "error":
        st.markdown(f"<div class='status-box error-box'>❌ {message}</div>", unsafe_allow_html=True)
    else:  # info
        st.markdown(f"<div class='status-box info-box'>ℹ️ {message}</div>", unsafe_allow_html=True)

st.title("📄🔍 KnowledgeWeaver-V1")
st.markdown("### Advanced Document Management with Multi-format Support and Filtering")

# No login/signup buttons in the main content area

# Create sidebar for login/signup
sidebar = st.sidebar
sidebar.title("📋 Authentication")

# Add login/signup buttons to sidebar
user = get_current_user()
if user:
    # User is logged in
    sidebar.markdown(f"### 👤 {user['username']}")
    sidebar.success("Your data will be saved permanently.")

    # Admin panel is only accessible by direct URL - no UI indication

    # Logout button
    if sidebar.button("🚪 Logout"):
        logout_user()
        st.rerun()
else:
    # User is not logged in
    sidebar.warning("Anonymous Mode: Data will not be saved permanently")
    if sidebar.button("🔑 Login"):
        st.session_state.show_auth_popup = True
        st.session_state.auth_popup_mode = "login"
        st.rerun()
    if sidebar.button("✏️ Sign Up"):
        st.session_state.show_auth_popup = True
        st.session_state.auth_popup_mode = "signup"
        st.rerun()

# Add information about the app
sidebar.markdown("---")
sidebar.markdown("## ℹ️ About")
sidebar.markdown("""
This application allows you to:
- Upload and process documents
- Search within documents using vector search
- Compare multiple documents
- Analyze images using AI
- Explore document knowledge graphs
""")

# Add chat history to sidebar
sidebar.markdown("---")
sidebar.markdown("## 💬 Chat History")

# Create a dropdown for chat history
if 'show_chat_history' not in st.session_state:
    st.session_state.show_chat_history = False

if sidebar.button('Show/Hide Chat History', key='toggle_chat_history'):
    st.session_state.show_chat_history = not st.session_state.show_chat_history

# Display recent chat history (limited to 10 entries)
if st.session_state.show_chat_history:
    # Get current user
    current_user = get_current_user()

    # Only show chat history for authenticated users
    if current_user:
        # Filter chat history for current user
        user_history = [entry for entry in st.session_state.chat_history
                       if entry.get('user_id') == current_user.get('user_id')]

        if user_history:
            # Sort by timestamp in descending order (newest first)
            sorted_history = sorted(user_history,
                                   key=lambda x: x.get('timestamp', ''),
                                   reverse=True)

            # Display the 10 most recent entries
            for i, entry in enumerate(sorted_history[:10]):
                sidebar.markdown(f"**Q: {entry['question'][:50]}{'...' if len(entry['question']) > 50 else ''}**")
                sidebar.markdown(f"A: {entry['answer'][:100]}{'...' if len(entry['answer']) > 100 else ''}")
                sidebar.markdown(f"Sources: {', '.join(entry.get('context_sources', ['Unknown'])[:2])}")
                sidebar.markdown(f"Time: {entry.get('timestamp', 'Unknown')}")
                sidebar.markdown("---")

            # Add a button to clear user's chat history
            if sidebar.button("🗑️ Clear My Chat History"):
                # Remove only this user's entries from chat history
                st.session_state.chat_history = [entry for entry in st.session_state.chat_history
                                               if entry.get('user_id') != current_user.get('user_id')]
                save_chat_history(st.session_state.chat_history)
                st.rerun()
        else:
            sidebar.info("No chat history available yet. Ask questions to see them appear here.")
    else:
        sidebar.info("Please log in to view your chat history.")

# Check if user is authenticated
if not st.session_state.authenticated:
    # Show login/signup page
    auth_success = render_auth_page(neo4j_url, neo4j_user, neo4j_password)

    # If popup is shown, don't proceed with the rest of the app
    if st.session_state.get("show_auth_popup", False):
        # This ensures the popup is displayed prominently
        st.stop()

    # If not authenticated, don't show the rest of the app
    if not auth_success:
        st.stop()

# Main content area (only shown to authenticated users)
main_content = st.container()
with main_content:
    # Show navigation links for authenticated users
    st.markdown("""
    <div style='display: flex; gap: 1rem; margin-bottom: 1rem;'>
        <a href='/' style='text-decoration: none;'>
            <div style='background-color: #4CAF50; color: white; padding: 0.5rem 1rem; border-radius: 0.5rem; text-align: center;'>
                📁 Document Management
            </div>
        </a>
        <a href='/image_analysis' style='text-decoration: none;'>
            <div style='background-color: #2196F3; color: white; padding: 0.5rem 1rem; border-radius: 0.5rem; text-align: center;'>
                📷 Image Analysis
            </div>
        </a>
        <a href='/document_comparison' style='text-decoration: none;'>
            <div style='background-color: #9C27B0; color: white; padding: 0.5rem 1rem; border-radius: 0.5rem; text-align: center;'>
                📊 Document Comparison
            </div>
        </a>
    </div>
    """, unsafe_allow_html=True)

    # Create two columns for file upload and embedding model selection
    upload_col, model_col = st.columns([3, 2])

    with upload_col:
        uploaded_files = st.file_uploader("Upload Documents", type=["pdf", "docx", "jpg", "png"], accept_multiple_files=True)

        # Add a session ID display and clear button
        if 'session_id' not in st.session_state:
            st.session_state.session_id = str(uuid.uuid4())

        st.caption(f"Session ID: {st.session_state.session_id[:8]}")
        if "vector" in st.session_state and st.button("Clear Session Data"):
            # Clear session data but keep chat history
            if 'vector' in st.session_state:
                del st.session_state.vector
            if 'all_file_types' in st.session_state:
                st.session_state.all_file_types = []
            if 'all_file_names' in st.session_state:
                st.session_state.all_file_names = []
            if 'all_upload_dates' in st.session_state:
                st.session_state.all_upload_dates = []
            st.session_state.filters = {
                'file_type': [],
                'file_name': [],
                'upload_date': []
            }
            st.session_state.session_id = str(uuid.uuid4())
            show_status("Session data cleared. You can upload new documents.", "success")
            st.rerun()

    with model_col:
        # Embedding model selection
        embedding_model = st.selectbox(
            "Select Embedding Model",
            options=list(EMBEDDING_MODELS.keys()),
            format_func=lambda x: EMBEDDING_MODELS[x]["name"],
            index=0,  # Default to text-embedding-3-small
            help="Select the embedding model to use for document vectorization"
        )

        # Show model details
        selected_model = EMBEDDING_MODELS[embedding_model]
        st.markdown(f"**Dimensions:** {selected_model['dimensions']}")
        st.markdown(f"**Description:** {selected_model['description']}")

if uploaded_files:
    # Initialize lists to collect all documents
    all_documents = []
    all_file_ids = []
    all_file_types = []
    all_file_names = []
    all_upload_dates = []

    # Process each uploaded file
    for uploaded_file in uploaded_files:
        # Show processing status
        processing_status = st.empty()

        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name

            # Get file extension and determine file type
            file_extension = os.path.splitext(uploaded_file.name)[1].lower()
            file_type = file_extension.replace('.', '')

            # Current timestamp for upload date
            upload_date = datetime.now().strftime("%Y-%m-%d")

            # Generate a unique file_id for the uploaded file
            file_id = str(uuid.uuid4())

            # Use our new document processing function
            documents = process_document(
                file_path=tmp_path,
                file_name=uploaded_file.name,
                file_type=file_type,
                file_id=file_id,
                upload_date=upload_date,
                progress_status=processing_status
            )

            if documents:
                # Add to our collection lists
                all_documents.extend(documents)
                all_file_ids.append(file_id)
                all_file_types.append(file_type)
                all_file_names.append(uploaded_file.name)
                all_upload_dates.append(upload_date)

                show_status(f"Successfully processed {uploaded_file.name}", "success")
            else:
                show_status(f"No content could be extracted from {uploaded_file.name}.", "warning")

        except Exception as e:
            show_status(f"Error processing file {uploaded_file.name}: {e}", "error")
            st.exception(e)
        finally:
            # Clear the processing status
            processing_status.empty()

    if all_documents:
        # Chunking
        splitter = RecursiveCharacterTextSplitter(chunk_size=3500, chunk_overlap=350)
        docs = splitter.split_documents(all_documents)

        # Add metadata to each chunk
        for doc in docs:
            # Get the source document if available in metadata
            source_doc_name = doc.metadata.get('source', '')

            # Find matching file by name
            file_index = 0
            if source_doc_name:
                for idx, name in enumerate(all_file_names):
                    if name == source_doc_name:
                        file_index = idx
                        break

            # Add metadata if not already present
            if "file_id" not in doc.metadata:
                file_id = all_file_ids[file_index] if file_index < len(all_file_ids) else str(uuid.uuid4())
                doc.metadata["file_id"] = file_id

            if "file_name" not in doc.metadata:
                doc.metadata["file_name"] = all_file_names[file_index] if file_index < len(all_file_names) else "unknown"

            if "file_type" not in doc.metadata:
                doc.metadata["file_type"] = all_file_types[file_index] if file_index < len(all_file_types) else "unknown"

            if "upload_date" not in doc.metadata:
                doc.metadata["upload_date"] = all_upload_dates[file_index] if file_index < len(all_upload_dates) else datetime.now().strftime("%Y-%m-%d")

        # Create embeddings based on selected model
        show_status(f"Using embedding model: {EMBEDDING_MODELS[embedding_model]['name']}", "info")

        # Check if any documents are images
        has_images = any(doc.metadata.get('is_image', False) for doc in docs)

        # Initialize embeddings with the selected model
        if has_images:
            show_status("Detected image documents, using multimodal embedding support", "info")
            embeddings = MultimodalEmbeddings(
                model=embedding_model,
                openai_api_key=openai_api_key,
                dimensions=EMBEDDING_MODELS[embedding_model]["dimensions"]
            )
        else:
            embeddings = OpenAIEmbeddings(
                model=embedding_model,
                openai_api_key=openai_api_key,
                dimensions=EMBEDDING_MODELS[embedding_model]["dimensions"]
            )

        # Create vector index in Neo4j with error handling for dimension mismatch
        vector_status = st.empty()

        # Check Neo4j database for existing vector index
        db_check = check_and_fix_neo4j_database(neo4j_url, neo4j_user, neo4j_password)

        # If index exists and dimensions don't match, we need to recreate it
        recreate_index = False
        if db_check.get("exists", False):
            existing_dimension = db_check.get("dimension")
            current_dimension = EMBEDDING_MODELS[embedding_model]["dimensions"]

            if existing_dimension and existing_dimension != current_dimension:
                show_status(f"Dimension mismatch detected: Existing index has {existing_dimension} dimensions, but current model uses {current_dimension} dimensions", "warning")
                recreate_index = True

        # Use our new vector store creation function
        try:
            vector_index = create_vector_store(
                docs=docs,
                embeddings=embeddings,
                neo4j_url=neo4j_url,
                neo4j_user=neo4j_user,
                neo4j_password=neo4j_password,
                recreate_index=recreate_index,
                progress_status=vector_status
            )

            # Save vector in session
            st.session_state.vector = vector_index

            # Update available filters
            update_available_filters(all_file_types, all_file_names, all_upload_dates)

            vector_status.empty()
            show_status(f"{len(uploaded_files)} document(s) uploaded and processed successfully!", "success")

        except Exception as e:
            vector_status.empty()
            show_status(f"Error creating vector store: {e}", "error")
            st.exception(e)

# Initialize ChatOpenAI LLM
llm = ChatOpenAI(api_key=openai_api_key, model="gpt-3.5-turbo")  # Use ChatOpenAI for chat-based models

# Custom Prompt with improved answer formatting
prompt = ChatPromptTemplate.from_template("""
Answer the question using ONLY the information in the provided context.
Be detailed and comprehensive in your response.

If the question contains multiple sub-questions, answer each one clearly.
If the question is complex, break it down into parts in your answer.
If the question asks for a comparison, clearly compare the items.
If the question is hypothetical, clearly state that you're providing information based on the context.

Always cite your sources at the end of your answer.

<context>
{context}
</context>

Question: {input}
""")

# Create document chain
document_chain = create_stuff_documents_chain(llm, prompt)

# Function to build filter based on selected filters
def build_filter_dict():
    filter_dict = {}

    # We no longer add a default file_id filter since we're handling multiple files
    # Only apply filters that the user has explicitly selected

    # Add other filters if selected
    if st.session_state.filters['file_type']:
        filter_dict["file_type"] = st.session_state.filters['file_type']
    if st.session_state.filters['file_name']:
        filter_dict["file_name"] = st.session_state.filters['file_name']
    if st.session_state.filters['upload_date']:
        filter_dict["upload_date"] = st.session_state.filters['upload_date']

    return filter_dict

# Function to export answer as JSON
def export_answer(question, answer, context_docs):
    export_data = {
        "question": question,
        "answer": answer,
        "context": [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            } for doc in context_docs
        ],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    # Create a download button for the JSON
    json_str = json.dumps(export_data, indent=2)
    st.download_button(
        label="📥 Download Answer as JSON",
        data=json_str,
        file_name=f"answer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json"
    )

# If vectors exist, set up retriever with filtering
if "vector" in st.session_state:
    # Display system status
    if not st.session_state.get('system_ready_shown', False):
        show_status("System ready for queries! You can now ask questions about your documents.", "success")
        st.session_state.system_ready_shown = True

    # Create a card-like container for the query section
    query_container = st.container()
    with query_container:
        st.markdown("### 🔍 Ask Questions About Your Documents")

        # Show active filters if any
        active_filters = []
        if st.session_state.filters['file_type']:
            active_filters.append(f"File Type: {', '.join(st.session_state.filters['file_type'])}")
        if st.session_state.filters['file_name']:
            active_filters.append(f"File Name: {', '.join(st.session_state.filters['file_name'])}")
        if st.session_state.filters['upload_date']:
            active_filters.append(f"Upload Date: {', '.join(st.session_state.filters['upload_date'])}")

        if active_filters:
            filter_text = " | ".join(active_filters)
            st.markdown(f"<div style='padding: 0.5rem; background-color: #f0f2f6; border-radius: 0.5rem; margin-bottom: 1rem;'><strong>Active Filters:</strong> {filter_text}</div>", unsafe_allow_html=True)

        # Query input
        query = st.text_input("💬 Ask a question about the documents:")

        # Analyze question when entered
        if query:
            # Analyze the question
            analysis = analyze_question(query)
            question_type = get_question_type_description(analysis["question_types"])

            # Show question analysis in an expander
            with st.expander("Question Analysis", expanded=False):
                st.markdown(f"**Question Type:** {question_type}")
                st.markdown(f"**Complexity:** {analysis['complexity_level'].capitalize()}")
                if analysis["complexity_factors"]:
                    st.markdown(f"**Complexity Factors:** {', '.join(analysis['complexity_factors'])}")
                st.markdown(f"**Suggested Answer Style:** {analysis['suggested_style']}")
                st.markdown(f"**Suggested Format:** {analysis['suggested_format']}")
        else:
            # Initialize analysis with defaults
            analysis = {"suggested_style": "Concise", "suggested_format": "Bullet Points"}

        # Answer style options
        answer_style_col1, answer_style_col2 = st.columns(2)
        with answer_style_col1:
            # Use suggested style if available
            default_style = analysis["suggested_style"]
            answer_style = st.selectbox(
                "Answer Style",
                ["Concise", "Detailed", "Comprehensive"],
                index=["Concise", "Detailed", "Comprehensive"].index(default_style),
                help="Choose how detailed you want the answer to be"
            )

        with answer_style_col2:
            # Use suggested format if available
            default_format = analysis["suggested_format"]
            answer_format = st.selectbox(
                "Answer Format",
                ["Bullet Points", "Paragraphs", "Step-by-Step"],
                index=["Bullet Points", "Paragraphs", "Step-by-Step"].index(default_format),
                help="Choose the format of the answer"
            )

        # Search button
        search_button = st.button("Search", key="search_button")

    # Process query when button is clicked or Enter is pressed in the text input
    if query and (search_button or not st.session_state.get('last_query') == query):
        st.session_state.last_query = query

        # Show query processing status
        query_status = st.empty()
        query_status.markdown(f"<div class='status-box info-box'>⏳ Processing query: '{query}'</div>", unsafe_allow_html=True)

        try:
            # Build filter based on selected filters
            filter_dict = build_filter_dict()

            # Show what filters are being applied
            if filter_dict:
                filter_display = ", ".join([f"{k}: {v}" for k, v in filter_dict.items()])
                show_status(f"Applying filters: {filter_display}", "info")

            # Set up retriever with filters
            retriever = st.session_state.vector.as_retriever(
                search_kwargs={"filter": filter_dict}
            )
            retrieval_chain = create_retrieval_chain(retriever, document_chain)

            with st.spinner("Thinking..."):
                try:
                    # Get response
                    response = retrieval_chain.invoke({"input": query})

                    # Clear status message
                    query_status.empty()

                    # Display answer with style information
                    st.markdown(f"### 🧠 Answer ({answer_style} / {answer_format})")

                    # Create a container with a nice border for the answer
                    answer_container = st.container()
                    with answer_container:
                        st.markdown("""
                        <div style="border: 1px solid #ddd; border-radius: 8px; padding: 20px; background-color: #f9f9f9;">
                        """, unsafe_allow_html=True)
                        st.write(response["answer"])
                        st.markdown("</div>", unsafe_allow_html=True)

                    # Extract file_id for graph visualization
                    if response["context"]:
                        file_id = response["context"][0].metadata.get("file_id")
                        st.session_state.current_file_id = file_id

                        # Extract keywords for graph - only extract once and store
                        if 'current_keywords' not in st.session_state or not st.session_state.current_keywords:
                            keywords = extract_keywords(query)
                            st.session_state.current_keywords = keywords

                        # Also store answer for graph visualization
                        st.session_state.current_answer = response["answer"]

                    # Add to chat history with user ID
                    user = get_current_user()
                    chat_entry = {
                        "question": query,
                        "answer": response["answer"],
                        "context_sources": [chunk.metadata.get("file_name", "Unknown") for chunk in response["context"]],
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "user_id": user["user_id"] if user else None,
                        "file_id": st.session_state.current_file_id if hasattr(st.session_state, 'current_file_id') else None
                    }
                    st.session_state.chat_history.append(chat_entry)
                    save_chat_history(st.session_state.chat_history)
                    show_status("Answer generated and saved to chat history", "success")

                    # Group context by document source
                    sources_dict = {}
                    for chunk in response["context"]:
                        source = chunk.metadata.get("file_name", "Unknown source")
                        if source not in sources_dict:
                            sources_dict[source] = []
                        sources_dict[source].append(chunk)

                    # Display context used
                    with st.expander("📄 Context Used", expanded=True):
                        st.markdown(f"**Sources used:** {len(sources_dict)} document(s)")
                        for source, chunks in sources_dict.items():
                            st.subheader(f"Source: {source}")
                            for i, chunk in enumerate(chunks):
                                with st.container():
                                    st.markdown(f"**Chunk {i+1}** | **Page:** {chunk.metadata.get('page', 'N/A')} | **Type:** {chunk.metadata.get('file_type', 'N/A')}")
                                    st.markdown(chunk.page_content)
                                    st.markdown("---")

                    # Document comparison section
                    if len(sources_dict) > 1:
                        with st.expander("📊 Document Comparison", expanded=True):
                            st.markdown("### Information from different sources")
                            st.markdown("This section shows how information compares across different documents.")

                            # Create columns for each source (up to 3 columns)
                            cols = st.columns(min(len(sources_dict), 3))

                            # Display content from each source in its own column
                            for i, (source, chunks) in enumerate(sources_dict.items()):
                                col_idx = i % len(cols)
                                with cols[col_idx]:
                                    st.markdown(f"**{source}**")
                                    for chunk in chunks[:2]:  # Limit to first 2 chunks per source
                                        st.markdown(f"*{chunk.metadata.get('file_type', 'unknown type')}*")
                                        st.markdown(chunk.page_content[:200] + "...")
                                        st.markdown("---")

                    # Knowledge graph visualization
                    if NEO4J_AVAILABLE and PYVIS_AVAILABLE and hasattr(st.session_state, 'current_file_id'):
                        st.markdown("### 📊 Knowledge Graph")

                        # Create a dropdown for viewing the knowledge graph
                        graph_expander = st.expander("View Knowledge Graphs", expanded=False)

                        with graph_expander:
                            # Create tabs for different graph types
                            graph_tabs = st.tabs(["Answer-Based Graph", "Query-Based Graph", "Full Document Graph"])

                            # Tab 1: Answer-based graph - Auto-generate
                            with graph_tabs[0]:
                                st.markdown("#### Answer-Based Knowledge Graph")
                                st.markdown("This graph shows entities and relationships extracted from the answer.")

                                # Auto-generate the answer-based graph
                                with st.spinner("Generating answer-based knowledge graph..."):
                                    # Use the stored answer if available
                                    answer = st.session_state.get('current_answer', response.get("answer", ""))

                                    # Check if we already have this graph in cache
                                    cache_key = f"answer_graph_{st.session_state.current_file_id}_{hash(answer)}"
                                    if cache_key in st.session_state.graph_cache:
                                        # Display from cache
                                        st.components.v1.html(
                                            st.session_state.graph_cache[cache_key],
                                            height=450
                                        )
                                    else:
                                        # Generate if not in cache
                                        display_answer_graph(
                                            answer=answer,
                                            query=query,
                                            file_id=st.session_state.current_file_id,
                                            height=400
                                        )

                            # Tab 2: Query-based graph
                            with graph_tabs[1]:
                                st.markdown("#### Query-Based Knowledge Graph")
                                st.markdown("This graph shows entities and relationships related to your query keywords.")

                                # Auto-generate the query-based graph using stored keywords
                                if 'current_keywords' in st.session_state and st.session_state.current_keywords:
                                    with st.spinner("Generating query-based knowledge graph..."):
                                        # Check if we already have this graph in cache
                                        keywords_str = ','.join(st.session_state.current_keywords)
                                        cache_key = f"query_graph_{st.session_state.current_file_id}_{hash(keywords_str)}"

                                        if cache_key in st.session_state.graph_cache:
                                            # Display from cache
                                            st.components.v1.html(
                                                st.session_state.graph_cache[cache_key],
                                                height=450
                                            )
                                        else:
                                            # Generate if not in cache
                                            display_query_graph(
                                                file_id=st.session_state.current_file_id,
                                                keywords=st.session_state.current_keywords,
                                                height=400
                                            )

                            # Tab 3: Full document graph - Auto-generate
                            with graph_tabs[2]:
                                st.markdown("#### Full Document Knowledge Graph")
                                st.markdown("This graph shows all entities and relationships in the document.")

                                # Auto-generate the full document graph
                                # This graph is generated once during document upload and cached
                                with st.spinner("Loading full document knowledge graph..."):
                                    # Check if we already have this graph in cache
                                    cache_key = f"full_graph_{st.session_state.current_file_id}"
                                    if cache_key in st.session_state.graph_cache:
                                        # Display from cache
                                        st.components.v1.html(
                                            st.session_state.graph_cache[cache_key],
                                            height=450
                                        )
                                    else:
                                        # Generate if not in cache
                                        display_document_graph(
                                            file_id=st.session_state.current_file_id,
                                            height=400
                                        )

                    # Export answer button
                    st.markdown("### Export Results")
                    export_answer(query, response["answer"], response["context"])

                except Exception as query_error:
                    query_status.empty()
                    show_status(f"Error generating answer: {query_error}", "error")
                    st.exception(query_error)
        except Exception as e:
            query_status.empty()
            show_status(f"Error setting up retrieval: {e}", "error")
            st.exception(e)
    elif not "vector" in st.session_state:
        show_status("Please upload a document first to start asking questions.", "info")