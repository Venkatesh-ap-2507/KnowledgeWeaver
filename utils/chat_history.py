"""
Chat history utilities for the KnowledgeWeaver application.
"""
import os
import json
import uuid
from datetime import datetime
import streamlit as st
from utils.auth_utils import get_current_user
from utils.ui_components import show_status

def load_chat_history():
    """
    Load chat history from disk
    
    Returns:
        List of chat history entries
    """
    try:
        if os.path.exists('chat_history.json'):
            with open('chat_history.json', 'r') as f:
                return json.load(f)
        return []
    except Exception as e:
        st.error(f"Error loading chat history: {e}")
        return []

def save_chat_history(history):
    """
    Save chat history to disk
    
    Args:
        history: List of chat history entries
    """
    try:
        with open('chat_history.json', 'w') as f:
            json.dump(history, f)
    except Exception as e:
        st.error(f"Error saving chat history: {e}")

def add_chat_entry(question, answer, file_id, file_name, graph_html=None):
    """
    Add a new entry to the chat history
    
    Args:
        question: User's question
        answer: AI's answer
        file_id: ID of the file used
        file_name: Name of the file used
        graph_html: HTML of the knowledge graph (optional)
    """
    # Get current user
    user = get_current_user()
    
    # Create chat entry
    chat_entry = {
        "question": question,
        "answer": answer,
        "file_id": file_id,
        "file_name": file_name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": user["user_id"] if user else None
    }
    
    # Add graph HTML if available
    if graph_html:
        chat_entry["graph_html"] = graph_html
    
    # Add to chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = load_chat_history()
    
    st.session_state.chat_history.append(chat_entry)
    save_chat_history(st.session_state.chat_history)
    
    return chat_entry

def render_chat_history_sidebar():
    """
    Render chat history in the sidebar
    """
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 💬 Chat History")
    
    # Create a toggle for chat history
    if 'show_chat_history' not in st.session_state:
        st.session_state.show_chat_history = True
    
    if st.sidebar.button('Show/Hide Chat History', key='toggle_chat_history'):
        st.session_state.show_chat_history = not st.session_state.show_chat_history
    
    # Display chat history
    if st.session_state.show_chat_history:
        # Get current user
        current_user = get_current_user()
        
        # Only show chat history for authenticated users
        if current_user:
            # Load chat history if not in session state
            if 'chat_history' not in st.session_state:
                st.session_state.chat_history = load_chat_history()
            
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
                    with st.sidebar.expander(f"Q: {entry['question'][:30]}{'...' if len(entry['question']) > 30 else ''}"):
                        st.markdown(f"**Question:** {entry['question']}")
                        st.markdown(f"**Answer:** {entry['answer'][:150]}{'...' if len(entry['answer']) > 150 else ''}")
                        st.markdown(f"**Source:** {entry.get('file_name', 'Unknown')}")
                        st.markdown(f"**Time:** {entry.get('timestamp', 'Unknown')}")
                        
                        # Show graph if available
                        if 'graph_html' in entry and entry['graph_html']:
                            if st.button("Show Graph", key=f"show_graph_{i}"):
                                # Set the selected entry for display in the main area
                                st.session_state.selected_chat_entry = entry
                                st.rerun()
                
                # Add a button to clear user's chat history
                if st.sidebar.button("🗑️ Clear My Chat History", key="clear_chat_history"):
                    # Remove only this user's entries from chat history
                    st.session_state.chat_history = [entry for entry in st.session_state.chat_history
                                                   if entry.get('user_id') != current_user.get('user_id')]
                    save_chat_history(st.session_state.chat_history)
                    st.rerun()
            else:
                st.sidebar.info("No chat history available yet. Ask questions to see them appear here.")
        else:
            st.sidebar.info("Please log in to view your chat history.")

def display_selected_chat_entry():
    """
    Display the selected chat entry in the main area
    """
    if 'selected_chat_entry' in st.session_state and st.session_state.selected_chat_entry:
        entry = st.session_state.selected_chat_entry
        
        st.markdown("## Chat History Entry")
        st.markdown(f"**Question:** {entry['question']}")
        st.markdown(f"**Answer:** {entry['answer']}")
        st.markdown(f"**Source:** {entry.get('file_name', 'Unknown')}")
        st.markdown(f"**Time:** {entry.get('timestamp', 'Unknown')}")
        
        # Show graph if available
        if 'graph_html' in entry and entry['graph_html']:
            st.markdown("### Knowledge Graph")
            st.components.v1.html(entry['graph_html'], height=500)
        
        # Add a button to clear the selected entry
        if st.button("Close", key="close_selected_entry"):
            del st.session_state.selected_chat_entry
            st.rerun()
        
        return True
    
    return False
