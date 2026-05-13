import { useState, useRef, useEffect } from "react";
import { Send, Upload, Cpu, ChevronDown, ChevronUp, FileText, Zap, X } from "lucide-react";

const API = "/api";

type Provider = "auto" | "claude" | "openai" | "ollama";
type MessageRole = "user" | "assistant";

interface Source {
  id: string;
  filename: string;
  content_preview: string;
  score: number;
  vector_rank: number | null;
  keyword_rank: number | null;
}

interface RoutingMeta {
  complexity_score: number;
  selected_provider: string;
  retrieval_confidence: number;
  fallback_used: boolean;
  latency_ms: number | null;
}

interface Message {
  role: MessageRole;
  content: string;
  sources?: Source[];
  routing?: RoutingMeta;
  streaming?: boolean;
}

interface Document {
  id: string;
  filename: string;
  created_at: string;
}

const PROVIDER_LABELS: Record<Provider, string> = {
  auto: "Auto Route",
  claude: "Claude",
  openai: "GPT-4o",
  ollama: "Local (Ollama)",
};

function ProviderBadge({ provider }: { provider: string }) {
  const colors: Record<string, string> = {
    claude: "bg-orange-100 text-orange-700",
    openai: "bg-green-100 text-green-700",
    ollama: "bg-blue-100 text-blue-700",
  };
  return (
    <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${colors[provider] || "bg-gray-100 text-gray-600"}`}>
      {provider}
    </span>
  );
}

function SourceCard({ source, index }: { source: Source; index: number }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="border border-gray-200 rounded-lg overflow-hidden text-sm">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center gap-2 px-3 py-2 bg-gray-50 hover:bg-gray-100 text-left"
      >
        <FileText size={14} className="text-gray-400 shrink-0" />
        <span className="text-gray-700 flex-1 truncate">{source.filename}</span>
        <span className="text-gray-400 text-xs shrink-0">
          score: {source.score.toFixed(3)}
        </span>
        {open ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
      </button>
      {open && (
        <div className="px-3 py-2 text-gray-600 text-xs leading-relaxed bg-white">
          {source.content_preview}
          <div className="mt-2 flex gap-3 text-gray-400">
            {source.vector_rank && <span>vector rank: #{source.vector_rank}</span>}
            {source.keyword_rank && <span>keyword rank: #{source.keyword_rank}</span>}
          </div>
        </div>
      )}
    </div>
  );
}

function MessageBubble({ msg }: { msg: Message }) {
  const [showSources, setShowSources] = useState(false);

  if (msg.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[75%] bg-indigo-600 text-white rounded-2xl rounded-tr-sm px-4 py-2.5 text-sm leading-relaxed">
          {msg.content}
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2 max-w-[85%]">
      <div className="bg-white border border-gray-200 rounded-2xl rounded-tl-sm px-4 py-3 text-sm leading-relaxed text-gray-800 shadow-sm">
        {msg.content}
        {msg.streaming && (
          <span className="inline-block w-1.5 h-4 bg-indigo-500 ml-1 animate-pulse rounded" />
        )}
      </div>

      {msg.routing && (
        <div className="flex items-center gap-2 px-1 flex-wrap">
          <ProviderBadge provider={msg.routing.selected_provider} />
          {msg.routing.fallback_used && (
            <span className="text-xs text-amber-600 bg-amber-50 px-2 py-0.5 rounded-full">fallback</span>
          )}
          <span className="text-xs text-gray-400">
            complexity: {(msg.routing.complexity_score * 100).toFixed(0)}%
          </span>
          {msg.routing.latency_ms && (
            <span className="text-xs text-gray-400 flex items-center gap-1">
              <Zap size={11} /> {msg.routing.latency_ms}ms
            </span>
          )}
        </div>
      )}

      {msg.sources && msg.sources.length > 0 && (
        <div className="px-1">
          <button
            onClick={() => setShowSources(!showSources)}
            className="text-xs text-indigo-600 hover:text-indigo-800 flex items-center gap-1"
          >
            {showSources ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
            {msg.sources.length} source{msg.sources.length > 1 ? "s" : ""}
          </button>
          {showSources && (
            <div className="mt-2 flex flex-col gap-1.5">
              {msg.sources.map((s, i) => <SourceCard key={s.id} source={s} index={i} />)}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [query, setQuery] = useState("");
  const [provider, setProvider] = useState<Provider>("auto");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [documents, setDocuments] = useState<Document[]>([]);
  const [showDocs, setShowDocs] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    fetchDocuments();
  }, []);

  async function fetchDocuments() {
    try {
      const res = await fetch(`${API}/documents`);
      const data = await res.json();
      setDocuments(data);
    } catch {}
  }

  async function uploadFile(file: File) {
    setUploading(true);
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch(`${API}/ingest`, { method: "POST", body: form });
      const data = await res.json();
      if (data.document_id) {
        await fetchDocuments();
      }
    } finally {
      setUploading(false);
    }
  }

  async function deleteDocument(id: string) {
    await fetch(`${API}/documents/${id}`, { method: "DELETE" });
    await fetchDocuments();
  }

  async function sendMessage() {
    if (!query.trim() || loading) return;

    const userMsg: Message = { role: "user", content: query };
    setMessages(prev => [...prev, userMsg]);
    setQuery("");
    setLoading(true);

    const assistantMsg: Message = { role: "assistant", content: "", streaming: true };
    setMessages(prev => [...prev, assistantMsg]);

    try {
      const res = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          preferred_provider: provider === "auto" ? null : provider,
          top_k: 5
        })
      });

      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let sources: Source[] = [];
      let routing: RoutingMeta | undefined;
      let content = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const text = decoder.decode(value);
        const lines = text.split("\n").filter(l => l.startsWith("data: "));

        for (const line of lines) {
          const json = JSON.parse(line.slice(6));
          if (json.type === "meta") {
            sources = json.sources;
            routing = json.routing;
          } else if (json.type === "token") {
            content += json.content;
            setMessages(prev => {
              const updated = [...prev];
              updated[updated.length - 1] = {
                role: "assistant",
                content,
                streaming: true,
                sources,
                routing
              };
              return updated;
            });
          } else if (json.type === "done") {
            setMessages(prev => {
              const updated = [...prev];
              updated[updated.length - 1] = {
                role: "assistant",
                content,
                streaming: false,
                sources,
                routing
              };
              return updated;
            });
          }
        }
      }
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 flex flex-col">
      {/* Header */}
      <header className="bg-white border-b border-gray-200 px-4 py-3 flex items-center justify-between sticky top-0 z-10">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 bg-indigo-600 rounded-lg flex items-center justify-center">
            <Cpu size={16} className="text-white" />
          </div>
          <span className="font-semibold text-gray-900">RAG Demo</span>
          <span className="text-xs text-gray-400">hybrid retrieval · multi-LLM routing</span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setShowDocs(!showDocs)}
            className="text-sm text-gray-600 hover:text-gray-900 flex items-center gap-1 px-3 py-1.5 rounded-lg hover:bg-gray-100"
          >
            <FileText size={14} />
            {documents.length} doc{documents.length !== 1 ? "s" : ""}
          </button>
          <button
            onClick={() => fileRef.current?.click()}
            disabled={uploading}
            className="flex items-center gap-1.5 bg-indigo-600 text-white text-sm px-3 py-1.5 rounded-lg hover:bg-indigo-700 disabled:opacity-50"
          >
            <Upload size={14} />
            {uploading ? "Uploading..." : "Upload"}
          </button>
          <input ref={fileRef} type="file" accept=".pdf,.txt,.md" className="hidden"
            onChange={e => e.target.files?.[0] && uploadFile(e.target.files[0])} />
        </div>
      </header>

      {/* Docs panel */}
      {showDocs && (
        <div className="bg-white border-b border-gray-200 px-4 py-3">
          {documents.length === 0 ? (
            <p className="text-sm text-gray-400">No documents ingested yet.</p>
          ) : (
            <div className="flex flex-wrap gap-2">
              {documents.map(doc => (
                <div key={doc.id} className="flex items-center gap-1.5 bg-gray-100 rounded-full px-3 py-1 text-sm text-gray-700">
                  <FileText size={12} className="text-gray-400" />
                  {doc.filename}
                  <button onClick={() => deleteDocument(doc.id)} className="text-gray-400 hover:text-red-500 ml-1">
                    <X size={12} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Messages */}
      <main className="flex-1 overflow-y-auto px-4 py-6 max-w-3xl mx-auto w-full">
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full text-center gap-3 mt-24">
            <div className="w-12 h-12 bg-indigo-100 rounded-2xl flex items-center justify-center">
              <Cpu size={24} className="text-indigo-600" />
            </div>
            <p className="text-gray-500 text-sm max-w-xs">
              Upload a document and start asking questions. Responses stream from the best available model.
            </p>
          </div>
        )}
        <div className="flex flex-col gap-4">
          {messages.map((msg, i) => <MessageBubble key={i} msg={msg} />)}
        </div>
        <div ref={bottomRef} />
      </main>

      {/* Input */}
      <footer className="bg-white border-t border-gray-200 px-4 py-3 sticky bottom-0">
        <div className="max-w-3xl mx-auto flex flex-col gap-2">
          <div className="flex items-center gap-2">
            <select
              value={provider}
              onChange={e => setProvider(e.target.value as Provider)}
              className="text-xs border border-gray-200 rounded-lg px-2 py-1.5 text-gray-600 bg-white focus:outline-none focus:ring-1 focus:ring-indigo-500"
            >
              {(Object.keys(PROVIDER_LABELS) as Provider[]).map(p => (
                <option key={p} value={p}>{PROVIDER_LABELS[p]}</option>
              ))}
            </select>
            <span className="text-xs text-gray-400">
              {provider === "auto" ? "complexity-based routing active" : `locked to ${PROVIDER_LABELS[provider]}`}
            </span>
          </div>
          <div className="flex gap-2">
            <input
              value={query}
              onChange={e => setQuery(e.target.value)}
              onKeyDown={e => e.key === "Enter" && !e.shiftKey && sendMessage()}
              placeholder="Ask a question about your documents..."
              className="flex-1 border border-gray-200 rounded-xl px-4 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
            <button
              onClick={sendMessage}
              disabled={loading || !query.trim()}
              className="bg-indigo-600 text-white px-4 py-2.5 rounded-xl hover:bg-indigo-700 disabled:opacity-40 flex items-center gap-1.5"
            >
              <Send size={16} />
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
