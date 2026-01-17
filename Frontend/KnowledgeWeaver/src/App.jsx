import { useState, useRef, useEffect } from "react";
import { Send } from "lucide-react";

function GraphRAG() {
  const [activeTab, setActiveTab] = useState("Knowledge Graph Analysis");
  const [uploadedFiles, setUploadedFiles] = useState([
    { name: "financial_report.pdf", type: "pdf" },
    { name: "diagram.png", type: "image" },
    { name: "research_paper.pdf", type: "pdf" }
  ]);
  
  const [chatHistory, setChatHistory] = useState([
    { 
      role: "assistant", 
      content: "Hello! I'm your GraphRAG assistant. You can upload documents and images, and I'll help you analyze them using knowledge graphs."
    },
    {
      role: "user",
      content: "I've uploaded a financial report. Can you extract the key entities and relationships?"
    },
    {
      role: "assistant",
      content: "I've analyzed the financial report and extracted entities like companies, executives, and financial metrics. I've also identified relationships between these entities. You can see the knowledge graph visualization on the right."
    },
    {
      role: "user",
      content: "Great! Can you tell me more about the relationship between"
    }
  ]);
  
  const [inputMessage, setInputMessage] = useState("");
  const messageEndRef = useRef(null);

  // Auto-scroll to bottom of messages
  useEffect(() => {
    messageEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatHistory]);

  // Handle sending a new message
  const handleSendMessage = () => {
    if (inputMessage.trim() === "") return;
    
    // Add user message to chat
    setChatHistory([...chatHistory, { role: "user", content: inputMessage }]);
    setInputMessage("");
    
    // Simulate assistant response (in a real app, this would be an API call)
    setTimeout(() => {
      setChatHistory(prev => [...prev, { 
        role: "assistant", 
        content: `I've processed your question about "${inputMessage}". What specific information would you like to know?` 
      }]);
    }, 1000);
  };

  // Handle file upload
  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    // Add file to uploaded files
    setUploadedFiles([...uploadedFiles, { 
      name: file.name, 
      type: file.type.includes('image') ? 'image' : 'pdf'
    }]);
    
    // Simulate processing message
    setChatHistory([...chatHistory, { 
      role: "assistant", 
      content: `I've received your file "${file.name}". Would you like me to analyze it?` 
    }]);
  };

  return (
    <div className="flex flex-col h-screen bg-gray-900 text-white">
      {/* Header */}
      <header className="flex items-center p-4 border-b border-gray-800">
        <div className="flex items-center">
          <div className="w-8 h-8 rounded bg-purple-600 flex items-center justify-center text-xl mr-2">K</div>
          <h1 className="text-xl font-bold text-purple-400">KnowledgeWeaver</h1>
        </div>
        <div className="ml-auto">
          <button className="px-4 py-2 bg-gray-700 rounded text-sm">Settings</button>
          <div className="ml-2 inline-block w-8 h-8 rounded-full bg-blue-500 text-center">U</div>
        </div>
      </header>
      
      {/* Main Content */}
      <div className="flex flex-1 overflow-hidden">
        {/* Left Sidebar */}
        <div className="w-64 border-r border-gray-800 flex flex-col">
          <div className="p-4 border-b border-gray-800">
            <h2 className="text-sm uppercase font-bold text-gray-400 mb-2">Chat History</h2>
            <div 
              className={`p-3 rounded-lg mb-2 cursor-pointer ${activeTab === "Knowledge Graph Analysis" ? "bg-purple-900" : "hover:bg-gray-800"}`} 
              onClick={() => setActiveTab("Knowledge Graph Analysis")}
            >
              <div className="flex items-center">
                <div className="w-6 h-6 rounded-full bg-purple-600 flex items-center justify-center mr-2">
                  <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z" />
                  </svg>
                </div>
                <span className="text-sm">Knowledge Graph Analysis</span>
              </div>
            </div>
            
            <div 
              className="p-3 rounded-lg mb-2 hover:bg-gray-800 cursor-pointer" 
              onClick={() => setActiveTab("Document Summarization")}
            >
              <div className="flex items-center">
                <div className="w-6 h-6 rounded bg-gray-700 flex items-center justify-center mr-2">
                  <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8l-6-6z" />
                  </svg>
                </div>
                <span className="text-sm">Document Summarization</span>
              </div>
            </div>
            
            <div 
              className="p-3 rounded-lg mb-2 hover:bg-gray-800 cursor-pointer"
              onClick={() => setActiveTab("Entity Recognition")}
            >
              <div className="flex items-center">
                <div className="w-6 h-6 rounded bg-blue-500 flex items-center justify-center mr-2">
                  <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <circle cx="12" cy="12" r="10" />
                    <circle cx="12" cy="12" r="4" />
                  </svg>
                </div>
                <span className="text-sm">Entity Recognition</span>
              </div>
            </div>
            
            <div 
              className="p-3 rounded-lg mb-2 hover:bg-gray-800 cursor-pointer"
              onClick={() => setActiveTab("Relationship Extraction")}
            >
              <div className="flex items-center">
                <div className="w-6 h-6 rounded bg-gray-700 flex items-center justify-center mr-2">
                  <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M18 13v6a2 2 0 01-2 2H5a2 2 0 01-2-2V8a2 2 0 012-2h6" />
                    <path d="M15 3h6v6" />
                    <path d="M10 14L21 3" />
                  </svg>
                </div>
                <span className="text-sm">Relationship Extraction</span>
              </div>
            </div>
          </div>
          
          <div className="p-4 border-b border-gray-800 flex-1">
            <h2 className="text-sm uppercase font-bold text-gray-400 mb-2">Documents & Images</h2>
            <label className="block w-full py-2 bg-purple-600 rounded-lg text-white text-sm mb-4 text-center cursor-pointer">
              + Upload File
              <input 
                type="file" 
                className="hidden" 
                onChange={handleFileUpload}
              />
            </label>
            
            {uploadedFiles.map((file, index) => (
              <div key={index} className="p-3 bg-gray-800 rounded-lg mb-2 flex items-center">
                <div className="w-6 h-6 rounded bg-gray-700 flex items-center justify-center mr-2">
                  {file.type === "pdf" ? (
                    <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8l-6-6z" />
                    </svg>
                  ) : (
                    <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                      <circle cx="8.5" cy="8.5" r="1.5" />
                      <path d="M21 15l-5-5L5 21" />
                    </svg>
                  )}
                </div>
                <span className="text-sm">{file.name}</span>
              </div>
            ))}
          </div>
          
          <div className="p-2 text-center text-xs text-gray-500">
            Made with by KnowledgeWeaver
          </div>
        </div>
        
        {/* Middle Chat Section */}
        <div className="flex-1 flex flex-col relative w-64 border-r border-gray-800 flex flex-col">
          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {chatHistory.map((message, index) => (
              <div key={index} className={`p-4 rounded-lg max-w-lg ${message.role === "assistant" ? "bg-gray-800" : "bg-purple-600 ml-auto"}`}>
                <p>{message.content}</p>
              </div>
            ))}
            <div ref={messageEndRef} />
          </div>
          
          {/* Input Area */}
          <div className="p-4 border-t border-gray-800 ">
            <div className="flex items-center bg-gray-800 rounded-lg p-2">
              <input
                type="text"
                placeholder="Ask a question about your documents..."
                className="flex-1 bg-transparent outline-none text-white"
                value={inputMessage}
                onChange={e => setInputMessage(e.target.value)}
                onKeyPress={e => e.key === 'Enter' && handleSendMessage()}
              />
              <button 
                className="p-2 bg-purple-600 rounded-full"
                onClick={handleSendMessage}
              >
                <Send size={16} />
              </button>
            </div>
          </div>
        </div>
        <div className="flex-1 p-4 flex flex-col">
            {/* Graph Controls */}
            <div className="flex gap-2 mb-4">
              <button className="px-3 py-1 bg-gray-700 text-sm rounded">Zoom In</button>
              <button className="px-3 py-1 bg-gray-700 text-sm rounded">Zoom Out</button>
              <button className="px-3 py-1 bg-gray-700 text-sm rounded">Reset</button>
              <div className="ml-auto flex gap-2">
                <button className="px-3 py-1 bg-gray-700 text-sm rounded">Filter</button>
                <button className="px-3 py-1 bg-gray-700 text-sm rounded">Export</button>
              </div>
            </div>
            
            {/* Graph Visualization */}
            <div className="flex-1 bg-gray-800 rounded-lg mb-4 relative overflow-hidden">
              {/* Simple graph visualization mockup */}
              <svg className="w-full h-full" viewBox="0 0 400 400">
                {/* Company Y node */}
                <circle cx="200" cy="100" r="20" fill="#9333ea" />
                <text x="200" y="100" textAnchor="middle" fill="white" fontSize="10">Company Y</text>
                
                {/* Company X node */}
                <circle cx="120" cy="150" r="20" fill="#10b981" />
                <text x="120" y="150" textAnchor="middle" fill="white" fontSize="10">Company X</text>
                
                {/* CFO node */}
                <circle cx="280" cy="150" r="15" fill="#f59e0b" />
                <text x="280" y="150" textAnchor="middle" fill="white" fontSize="10">CFO</text>
                
                {/* Subsidiary node */}
                <circle cx="150" cy="220" r="15" fill="#3b82f6" />
                <text x="150" y="220" textAnchor="middle" fill="white" fontSize="10">Subsidiary</text>
                
                {/* Project node */}
                <circle cx="250" cy="200" r="15" fill="#ef4444" />
                <text x="250" y="200" textAnchor="middle" fill="white" fontSize="10">Project</text>
                
                {/* Connections */}
                <path d="M190 110 L130 140" stroke="#9333ea" strokeWidth="2" strokeDasharray="5,5" opacity="0.6" />
                <path d="M210 110 L270 140" stroke="#9333ea" strokeWidth="2" strokeDasharray="5,5" opacity="0.6" />
                <path d="M130 160 L150 205" stroke="#10b981" strokeWidth="2" strokeDasharray="5,5" opacity="0.6" />
                <path d="M280 165 L255 190" stroke="#f59e0b" strokeWidth="2" strokeDasharray="5,5" opacity="0.6" />
                <path d="M165 215 L235 200" stroke="#3b82f6" strokeWidth="2" strokeDasharray="5,5" opacity="0.6" />
                <path d="M200 120 L250 180" stroke="#9333ea" strokeWidth="2" strokeDasharray="5,5" opacity="0.6" />
              </svg>
              
              {/* Knowledge Base Card */}
              <div className="absolute bottom-4 right-4 w-48 h-24 bg-gray-900 rounded-lg flex items-center justify-center">
                <span className="text-purple-400 font-bold tracking-wider">KNOWLEDGE BASE</span>
              </div>
            </div>
            </div>
        {/* Right Visualization Panel */}
        <div className="w-96 border-l border-gray-800 flex flex-col">
          <div className="p-4 border-b border-gray-800 flex justify-between items-center">
            <h2 className="text-sm uppercase font-bold text-gray-400">Document Preview</h2>
            <button className="text-gray-400 hover:text-white">
              <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <line x1="18" y1="6" x2="6" y2="18"></line>
                <line x1="6" y1="6" x2="18" y2="18"></line>
              </svg>
            </button>
          </div>
          

            
            {/* Document Metadata */}
            <div>
              <h3 className="text-sm uppercase font-bold text-gray-400 mb-2">Document Metadata</h3>
              <div className="space-y-2">
                <div className="flex justify-between">
                  <span className="text-sm text-gray-400">File Name:</span>
                  <span className="text-sm">financial_report.pdf</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-sm text-gray-400">File Size:</span>
                  <span className="text-sm">2.4 MB</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-sm text-gray-400">Uploaded:</span>
                  <span className="text-sm">April 23, 2025</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-sm text-gray-400">Entities:</span>
                  <span className="text-sm">42</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-sm text-gray-400">Relationships:</span>
                  <span className="text-sm">65</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    
  );
}

export default GraphRAG;