"""
Knowledge Graph Module for KnowledgeWeaver

This module handles all knowledge graph operations including:
- Entity extraction from text
- Triple parsing and storage in Neo4j
- Graph generation for queries and documents
- Visualization of knowledge graphs
"""

import os
import tempfile
import uuid
from datetime import datetime
import networkx as nx
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

# Import necessary libraries
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

# Try to import optional dependencies
try:
    from pyvis.network import Network
    PYVIS_AVAILABLE = True
except ImportError:
    PYVIS_AVAILABLE = False

try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False
    class GraphDatabase:
        @staticmethod
        def driver(*args, **kwargs):
            return None

# Load environment variables
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
neo4j_url = os.getenv("NEO4J_URI")
neo4j_user = os.getenv("NEO4J_USER")
neo4j_password = os.getenv("NEO4J_PASSWORD")

# Helper function to show status messages
def show_status(message, status_type="info"):
    """Display a styled status message"""
    if status_type == "success":
        st.markdown(f"<div class='status-box success-box'>✅ {message}</div>", unsafe_allow_html=True)
    elif status_type == "warning":
        st.markdown(f"<div class='status-box warning-box'>⚠️ {message}</div>", unsafe_allow_html=True)
    elif status_type == "error":
        st.markdown(f"<div class='status-box error-box'>❌ {message}</div>", unsafe_allow_html=True)
    else:  # info
        st.markdown(f"<div class='status-box info-box'>ℹ️ {message}</div>", unsafe_allow_html=True)

def extract_entities_from_text(text, file_id):
    """Extract entities and relationships from text using OpenAI"""
    if not openai_api_key:
        return []

    # Use a fast model with optimized parameters
    chat = ChatOpenAI(
        openai_api_key=openai_api_key,
        model="gpt-3.5-turbo",
        temperature=0.0,
        max_tokens=500
    )

    prompt = f"""
    Extract key entities and relationships as triples: subject - relation - object.
    Focus on important entities only.
    Return ONLY a list of triples, one per line.

    Content:
    {text[:2000]}
    """

    try:
        response = chat.invoke([HumanMessage(content=prompt)])
        return parse_triples(response.content)
    except Exception as e:
        if st.session_state.get('debug_mode', False):
            show_status(f"Error extracting entities: {str(e)}", "error")
        return []

def extract_entities_from_answer(answer, query, file_id):
    """Extract entities and relationships from an answer to a specific query"""
    if not openai_api_key:
        return []

    # Use a fast model with optimized parameters
    chat = ChatOpenAI(
        openai_api_key=openai_api_key,
        model="gpt-3.5-turbo",
        temperature=0.0,
        max_tokens=500
    )

    prompt = f"""
    Extract key entities and relationships as triples: subject - relation - object.
    Focus on important entities mentioned in the answer to the query.
    Return ONLY a list of triples, one per line.

    Query: {query}
    Answer: {answer}
    """

    try:
        response = chat.invoke([HumanMessage(content=prompt)])
        triples = parse_triples(response.content)

        # Store these triples with a special tag for the query
        if triples:
            store_query_triples(triples, file_id, query)

        return triples
    except Exception as e:
        if st.session_state.get('debug_mode', False):
            show_status(f"Error extracting entities from answer: {str(e)}", "error")
        return []

def parse_triples(triples_text):
    """Parse triples from text"""
    parsed_triples = []

    # Parse as plain triples (subject - relation - object)
    for line in triples_text.split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue

        if ' - ' in line:
            parts = line.split(' - ')
            if len(parts) >= 3:
                subject = parts[0].strip()
                relation = parts[1].strip()
                obj = ' - '.join(parts[2:]).strip()
                parsed_triples.append((subject, relation, obj))

    return parsed_triples

def store_triples_in_neo4j(triples, file_id):
    """Store triples in Neo4j"""
    if not check_neo4j_connection() or not triples:
        return False

    try:
        driver = GraphDatabase.driver(neo4j_url, auth=(neo4j_user, neo4j_password))
        with driver.session() as session:
            # Process each triple
            for subject, relation, obj in triples:
                # Create the basic triple structure
                query = """
                MERGE (s:Entity {name: $subject, file_id: $file_id})
                MERGE (o:Entity {name: $object, file_id: $file_id})
                MERGE (s)-[r:RELATION {type: $relation, file_id: $file_id}]->(o)
                """

                session.run(
                    query,
                    subject=subject, object=obj, relation=relation,
                    file_id=file_id
                )
        driver.close()
        return True
    except Exception as e:
        if st.session_state.get('debug_mode', False):
            show_status(f"Error storing in Neo4j: {str(e)}", "error")
        return False

def store_query_triples(triples, file_id, query):
    """Store triples related to a specific query"""
    if not check_neo4j_connection() or not triples:
        return False

    # Generate a unique query ID
    query_id = str(uuid.uuid4())

    try:
        driver = GraphDatabase.driver(neo4j_url, auth=(neo4j_user, neo4j_password))
        with driver.session() as session:
            # Create a Query node
            session.run(
                """
                CREATE (q:Query {
                    id: $query_id,
                    text: $query_text,
                    file_id: $file_id,
                    timestamp: $timestamp
                })
                """,
                query_id=query_id,
                query_text=query,
                file_id=file_id,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )

            # Process each triple and link to the query
            for subject, relation, obj in triples:
                # Create the triple structure and link to query
                query = """
                MERGE (s:Entity {name: $subject, file_id: $file_id})
                MERGE (o:Entity {name: $object, file_id: $file_id})
                MERGE (s)-[r:RELATION {type: $relation, file_id: $file_id}]->(o)
                WITH s, o
                MATCH (q:Query {id: $query_id})
                MERGE (s)-[:MENTIONED_IN]->(q)
                MERGE (o)-[:MENTIONED_IN]->(q)
                """

                session.run(
                    query,
                    subject=subject, object=obj, relation=relation,
                    file_id=file_id, query_id=query_id
                )
        driver.close()
        return True
    except Exception as e:
        if st.session_state.get('debug_mode', False):
            show_status(f"Error storing query triples in Neo4j: {str(e)}", "error")
        return False

def display_document_graph(file_id, height=500):
    """Display a full document knowledge graph"""
    try:
        # Check if PyVis is available
        if 'Network' not in globals():
            show_status("Graph visualization requires PyVis", "warning")
            return

        # Check Neo4j connection
        if not check_neo4j_connection():
            show_status("Graph visualization requires Neo4j connection", "warning")
            return

        # Debug information
        if st.session_state.get('debug_mode', False):
            show_status(f"Attempting to generate document graph for file_id: {file_id}", "info")

        # Check if entities exist for this file_id
        entities_exist, message = check_entities_exist(file_id)
        if st.session_state.get('debug_mode', False):
            show_status(message, "info" if entities_exist else "warning")

        if not entities_exist:
            st.warning("Cannot generate knowledge graph: No entities found for this document.")
            st.markdown("This could be because:")
            st.markdown("1. The document hasn't been processed properly")
            st.markdown("2. No entities were extracted during processing")
            st.markdown("3. The file_id is incorrect")
            return

        # Check cache first
        cache_key = f"full_graph_{file_id}"
        if cache_key in st.session_state.graph_cache:
            if st.session_state.get('debug_mode', False):
                show_status("Using cached graph", "info")
            components.html(st.session_state.graph_cache[cache_key], height=height+50)
            return

        # Show progress
        with st.spinner("Generating document graph..."):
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

                    # Debug information
                    if st.session_state.get('debug_mode', False):
                        show_status(f"Executing Neo4j query with file_id: {file_id}", "info")

                    result = session.run(query, {"file_id": file_id})

                    # Count records for debugging
                    records = list(result)
                    if st.session_state.get('debug_mode', False):
                        show_status(f"Found {len(records)} relationships in Neo4j", "info")

                    # Build the graph
                    for record in records:
                        G.add_node(record["from"])
                        G.add_node(record["to"])
                        G.add_edge(record["from"], record["to"], label=record["rel"])
                driver.close()
            except Exception as e:
                show_status(f"Error querying Neo4j: {str(e)}", "error")
                if st.session_state.get('debug_mode', False):
                    st.exception(e)
                return

            if not G.nodes():
                st.warning("No relationships found for this document. This could be because:")
                st.markdown("1. The document hasn't been processed properly")
                st.markdown("2. No entities were extracted during processing")
                st.markdown("3. The file_id is incorrect")

                if st.session_state.get('debug_mode', False):
                    show_status(f"Current file_id: {file_id}", "info")
                return

            # Create visualization
            html_content = create_graph_visualization(G, height)

            # Cache the graph
            st.session_state.graph_cache[cache_key] = html_content

            # Display
            components.html(html_content, height=height+50)

            # Add download button
            st.download_button(
                label="Download Graph as HTML",
                data=html_content,
                file_name=f"document_graph_{file_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}.html",
                mime="text/html"
            )
    except Exception as e:
        st.error(f"Error generating document knowledge graph: {str(e)}")
        if st.session_state.get('debug_mode', False):
            st.exception(e)

def display_query_graph(file_id, query=None, keywords=None, height=500):
    """Display a query-based knowledge graph"""
    try:
        # Check if PyVis is available
        if 'Network' not in globals():
            show_status("Graph visualization requires PyVis", "warning")
            return

        # Check Neo4j connection
        if not check_neo4j_connection():
            show_status("Graph visualization requires Neo4j connection", "warning")
            return

        # Check cache first
        cache_key = f"query_graph_{file_id}_{query if query else ','.join(keywords) if keywords else 'unknown'}"
        if cache_key in st.session_state.graph_cache:
            components.html(st.session_state.graph_cache[cache_key], height=height+50)
            return

        # Show progress
        with st.spinner("Generating query-based graph..."):
            G = nx.DiGraph()

            try:
                driver = GraphDatabase.driver(neo4j_url, auth=(neo4j_user, neo4j_password))
                with driver.session() as session:
                    if query:
                        # Try to find the Query node first
                        query_result = session.run(
                            """
                            MATCH (q:Query {file_id: $file_id})
                            WHERE q.text = $query_text
                            RETURN q.id AS query_id
                            LIMIT 1
                            """,
                            file_id=file_id, query_text=query
                        )

                        records = list(query_result)
                        if records:
                            # If we have a Query node, get entities mentioned in it
                            query_id = records[0]["query_id"]
                            result = session.run(
                                """
                                MATCH (a:Entity)-[:MENTIONED_IN]->(q:Query {id: $query_id})
                                MATCH (a)-[r:RELATION]->(b:Entity)
                                WHERE b.file_id = $file_id
                                RETURN a.name AS from, r.type AS rel, b.name AS to
                                UNION
                                MATCH (a:Entity)-[r:RELATION]->(b:Entity)-[:MENTIONED_IN]->(q:Query {id: $query_id})
                                WHERE a.file_id = $file_id
                                RETURN a.name AS from, r.type AS rel, b.name AS to
                                LIMIT 100
                                """,
                                query_id=query_id, file_id=file_id
                            )
                        else:
                            # Fallback to keyword-based search
                            keywords = extract_keywords(query)
                            result = get_keyword_based_graph(session, file_id, keywords)
                    elif keywords:
                        # Use keywords for graph generation
                        result = get_keyword_based_graph(session, file_id, keywords)
                    else:
                        # No query or keywords, return empty result
                        result = []

                    # Build the graph
                    for record in result:
                        G.add_node(record["from"])
                        G.add_node(record["to"])
                        G.add_edge(record["from"], record["to"], label=record["rel"])
                driver.close()
            except Exception as e:
                show_status(f"Error querying Neo4j: {str(e)}", "error")
                if st.session_state.get('debug_mode', False):
                    st.exception(e)
                return

            if not G.nodes():
                st.info("No relationships found for this query. Try asking a more specific question.")
                return

            # Create visualization
            html_content = create_graph_visualization(G, height)

            # Cache the graph
            st.session_state.graph_cache[cache_key] = html_content

            # Display
            components.html(html_content, height=height+50)

            # Add download button
            st.download_button(
                label="Download Graph as HTML",
                data=html_content,
                file_name=f"query_graph_{file_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}.html",
                mime="text/html"
            )
    except Exception as e:
        st.error(f"Error generating query-based knowledge graph: {str(e)}")
        if st.session_state.get('debug_mode', False):
            st.exception(e)

def get_keyword_based_graph(session, file_id, keywords):
    """Get graph data based on keywords"""
    query = """
    MATCH (a:Entity {file_id: $file_id})
    WHERE any(keyword IN $keywords WHERE toLower(a.name) CONTAINS toLower(keyword))
    MATCH (a)-[r:RELATION]->(b:Entity {file_id: $file_id})
    RETURN a.name AS from, r.type AS rel, b.name AS to
    LIMIT 75
    UNION
    MATCH (a:Entity {file_id: $file_id})-[r:RELATION]->(b:Entity {file_id: $file_id})
    WHERE any(keyword IN $keywords WHERE toLower(b.name) CONTAINS toLower(keyword))
    RETURN a.name AS from, r.type AS rel, b.name AS to
    LIMIT 75
    """
    return session.run(query, {"file_id": file_id, "keywords": keywords})

def create_graph_visualization(G, height=500):
    """Create an HTML visualization of a graph"""
    # Create visualization
    net = Network(height=f"{height}px", width="100%", directed=True, notebook=False)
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

    return html_content

def extract_keywords(text):
    """Extract keywords from text for graph visualization"""
    import re
    from collections import Counter

    # Extract words, filter by length, get most common
    words = [w.lower() for w in re.findall(r'\b[a-zA-Z]\w+\b', text) if len(w) > 3]
    stop_words = {'what', 'when', 'where', 'which', 'who', 'why', 'how', 'this', 'that', 'these', 'those', 'with', 'from', 'about'}
    words = [w for w in words if w not in stop_words]

    return [word for word, _ in Counter(words).most_common(5)]

def check_neo4j_connection():
    """Check if Neo4j is available and return connection status"""
    try:
        # First check if the Neo4j module is available
        if 'GraphDatabase' not in globals():
            return False

        # Then try to connect
        driver = GraphDatabase.driver(neo4j_url, auth=(neo4j_user, neo4j_password))
        with driver.session() as session:
            result = session.run("RETURN 1 AS test")
            list(result)  # Consume the result
        driver.close()
        return True
    except Exception:
        return False

def check_entities_exist(file_id):
    """Check if entities exist for a given file_id"""
    # Check Neo4j connection first
    if not check_neo4j_connection():
        return False, "Neo4j is not available"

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

def display_answer_graph(answer, query, file_id, height=500):
    """Display a graph based on the answer without re-extracting entities"""
    try:
        # Check if PyVis is available
        if 'Network' not in globals():
            show_status("Graph visualization requires PyVis", "warning")
            return

        # Check Neo4j connection
        if not check_neo4j_connection():
            show_status("Graph visualization requires Neo4j connection", "warning")
            return

        # Use the keywords from the answer to find relevant entities
        # This avoids re-extracting entities which is inefficient
        keywords = extract_keywords(answer)

        # Add keywords from the query for better context
        query_keywords = extract_keywords(query)
        for kw in query_keywords:
            if kw not in keywords:
                keywords.append(kw)

        # Display the graph using the keywords
        with st.spinner("Generating answer-based knowledge graph..."):
            # Use the existing graph data in Neo4j
            display_query_graph(file_id, keywords=keywords, height=height)

    except Exception as e:
        st.error(f"Error generating answer-based knowledge graph: {str(e)}")
        if st.session_state.get('debug_mode', False):
            st.exception(e)
