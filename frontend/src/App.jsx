import React, { useState, useEffect, useRef } from "react";
import {
    Search,
    Upload,
    X,
    ExternalLink,
    AlertCircle,
    CheckCircle,
    Loader2,
    ChevronDown,
    ChevronUp,
    Info,
} from "lucide-react";

const API_BASE = "http://localhost:8000";

const Tooltip = ({ text }) => (
    <div className="group relative inline-block ml-1">
        <Info className="w-4 h-4 text-slate-400 hover:text-slate-600 cursor-help" />
        <div className="invisible group-hover:visible absolute z-10 w-64 p-2 mt-1 text-xs text-white bg-slate-800 rounded-lg shadow-lg left-0 top-full">
            {text}
        </div>
    </div>
);

function App() {
    const [activeTab, setActiveTab] = useState("claims");
    const [logs, setLogs] = useState([]);
    const [isLoading, setIsLoading] = useState(false);

    // Claims search state
    const [query, setQuery] = useState("");
    const [maxResults, setMaxResults] = useState(100);
    const [topK, setTopK] = useState(150);
    const [maxClaimsPerChunk, setMaxClaimsPerChunk] = useState(2);
    const [claimsResult, setClaimsResult] = useState(null);
    const [selectedClaim, setSelectedClaim] = useState(null);

    // Contradictions state
    const [uploadedFile, setUploadedFile] = useState(null);
    const [similarityK, setSimilarityK] = useState(15);
    const [contradictionsResult, setContradictionsResult] = useState(null);
    const [selectedContradiction, setSelectedContradiction] = useState(null);

    const [error, setError] = useState(null);
    const [showAdvanced, setShowAdvanced] = useState(false);
    const logsEndRef = useRef(null);

    useEffect(() => {
        const eventSource = new EventSource(`${API_BASE}/logs`);

        eventSource.onmessage = (event) => {
            const logEntry = event.data;
            // Only add the message part, not "event: log"
            if (logEntry && logEntry.trim()) {
                setLogs((prev) => [
                    ...prev,
                    { text: logEntry, timestamp: Date.now() },
                ]);
            }
        };

        eventSource.onerror = () => {
            eventSource.close();
        };

        return () => eventSource.close();
    }, []);

    useEffect(() => {
        logsEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }, [logs]);

    const handleResearch = async () => {
        if (!query.trim()) {
            setError("Please enter a research query");
            return;
        }

        setIsLoading(true);
        setError(null);
        setLogs([]);
        setClaimsResult(null);

        try {
            const response = await fetch(`${API_BASE}/research`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    query,
                    max_results: maxResults,
                    top_k: topK,
                    max_claims_per_chunk: maxClaimsPerChunk,
                }),
            });

            if (!response.ok) {
                throw new Error(
                    `HTTP ${response.status}: ${response.statusText}`
                );
            }

            const data = await response.json();
            setClaimsResult(data);
        } catch (err) {
            setError(err.message || "Failed to fetch research data");
        } finally {
            setIsLoading(false);
        }
    };

    const handleFileUpload = (e) => {
        const file = e.target.files[0];
        if (file) {
            if (!file.name.endsWith(".pdf") && !file.name.endsWith(".txt")) {
                setError("Please upload a PDF or TXT file");
                return;
            }
            setUploadedFile(file);
            setError(null);
        }
    };

    const handleContradictionDetection = async () => {
        if (!uploadedFile) {
            setError("Please upload a file first");
            return;
        }

        setIsLoading(true);
        setError(null);
        setLogs([]);
        setContradictionsResult(null);

        const formData = new FormData();
        formData.append("file", uploadedFile);
        formData.append("similarity_k", similarityK.toString());

        try {
            const response = await fetch(`${API_BASE}/contradictions`, {
                method: "POST",
                body: formData,
            });

            if (!response.ok) {
                throw new Error(
                    `HTTP ${response.status}: ${response.statusText}`
                );
            }

            const data = await response.json();
            setContradictionsResult(data);
        } catch (err) {
            setError(err.message || "Failed to detect contradictions");
        } finally {
            setIsLoading(false);
        }
    };

    const getArxivUrl = (arxivId) => {
        return `https://arxiv.org/abs/${arxivId}`;
    };

    const handleTabChange = (tab) => {
        setActiveTab(tab);
        setLogs([]);
    };

    return (
        <div className="min-h-screen bg-gradient-to-br from-slate-50 to-slate-100">
            <div className="max-w-7xl mx-auto px-4 py-8">
                <header className="mb-8">
                    <h1 className="text-4xl font-light text-slate-800 mb-2">
                        Research Copilot
                    </h1>
                    <p className="text-slate-600">
                        Discover atomic claims and detect contradictions in
                        academic literature
                    </p>
                </header>

                <div className="flex gap-4 mb-6 border-b border-slate-200">
                    <button
                        onClick={() => handleTabChange("claims")}
                        className={`px-6 py-3 font-medium transition-colors ${
                            activeTab === "claims"
                                ? "text-blue-600 border-b-2 border-blue-600"
                                : "text-slate-500 hover:text-slate-700"
                        }`}
                    >
                        Atomic Claims
                    </button>
                    <button
                        onClick={() => handleTabChange("contradictions")}
                        className={`px-6 py-3 font-medium transition-colors ${
                            activeTab === "contradictions"
                                ? "text-blue-600 border-b-2 border-blue-600"
                                : "text-slate-500 hover:text-slate-700"
                        }`}
                    >
                        Contradiction Detection
                    </button>
                </div>

                {error && (
                    <div className="mb-6 p-4 bg-red-50 border border-red-200 rounded-lg flex items-start gap-3">
                        <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
                        <div className="text-red-800">{error}</div>
                    </div>
                )}

                {activeTab === "claims" && (
                    <div className="space-y-6">
                        <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
                            <div className="space-y-4">
                                <div>
                                    <label className="block text-sm font-medium text-slate-700 mb-2">
                                        Research Query
                                    </label>
                                    <div className="flex gap-3">
                                        <input
                                            type="text"
                                            value={query}
                                            onChange={(e) =>
                                                setQuery(e.target.value)
                                            }
                                            onKeyPress={(e) =>
                                                e.key === "Enter" &&
                                                handleResearch()
                                            }
                                            placeholder="Enter your research topic (e.g., RAG Chunking)"
                                            className="flex-1 px-4 py-3 border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                                            disabled={isLoading}
                                        />
                                        <button
                                            onClick={handleResearch}
                                            disabled={isLoading}
                                            className="px-6 py-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed transition-colors flex items-center gap-2"
                                        >
                                            {isLoading ? (
                                                <>
                                                    <Loader2 className="w-5 h-5 animate-spin" />
                                                    Processing
                                                </>
                                            ) : (
                                                <>
                                                    <Search className="w-5 h-5" />
                                                    Search
                                                </>
                                            )}
                                        </button>
                                    </div>
                                </div>

                                <button
                                    onClick={() =>
                                        setShowAdvanced(!showAdvanced)
                                    }
                                    className="flex items-center gap-2 text-sm text-slate-600 hover:text-slate-800 transition-colors"
                                >
                                    {showAdvanced ? (
                                        <ChevronUp className="w-4 h-4" />
                                    ) : (
                                        <ChevronDown className="w-4 h-4" />
                                    )}
                                    Advanced Options
                                </button>

                                {showAdvanced && (
                                    <div className="grid grid-cols-3 gap-4 pt-2">
                                        <div>
                                            <label className="block text-sm font-medium text-slate-700 mb-2 flex items-center">
                                                Max Documents to Fetch
                                                <Tooltip text="Maximum number of research papers to download from arXiv for analysis" />
                                            </label>
                                            <input
                                                type="number"
                                                value={maxResults}
                                                onChange={(e) =>
                                                    setMaxResults(
                                                        parseInt(e.target.value)
                                                    )
                                                }
                                                className="w-full px-4 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                                                disabled={isLoading}
                                            />
                                        </div>
                                        <div>
                                            <label className="block text-sm font-medium text-slate-700 mb-2 flex items-center">
                                                Top Chunks to Retrieve
                                                <Tooltip text="Number of most relevant text chunks to retrieve from the vector database for claim extraction" />
                                            </label>
                                            <input
                                                type="number"
                                                value={topK}
                                                onChange={(e) =>
                                                    setTopK(
                                                        parseInt(e.target.value)
                                                    )
                                                }
                                                className="w-full px-4 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                                                disabled={isLoading}
                                            />
                                        </div>
                                        <div>
                                            <label className="block text-sm font-medium text-slate-700 mb-2 flex items-center">
                                                Max Claims per Chunk
                                                <Tooltip text="Maximum number of atomic claims to extract from each text chunk" />
                                            </label>
                                            <input
                                                type="number"
                                                value={maxClaimsPerChunk}
                                                onChange={(e) =>
                                                    setMaxClaimsPerChunk(
                                                        parseInt(e.target.value)
                                                    )
                                                }
                                                className="w-full px-4 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                                                disabled={isLoading}
                                            />
                                        </div>
                                    </div>
                                )}
                            </div>
                        </div>

                        {claimsResult && (
                            <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
                                <div className="flex items-center justify-between mb-6">
                                    <h2 className="text-2xl font-light text-slate-800">
                                        Results
                                    </h2>
                                    <div className="text-sm text-slate-600">
                                        {claimsResult.claims.length} claims from{" "}
                                        {claimsResult.num_documents_considered}{" "}
                                        documents
                                    </div>
                                </div>

                                <div className="space-y-3">
                                    {claimsResult.claims.map((claim, idx) => (
                                        <div
                                            key={idx}
                                            onClick={() =>
                                                setSelectedClaim(claim)
                                            }
                                            className="p-4 border border-slate-200 rounded-lg hover:border-blue-400 hover:bg-blue-50 cursor-pointer transition-all"
                                        >
                                            <div className="flex items-start justify-between gap-4">
                                                <p className="text-slate-800 flex-1">
                                                    {claim.claim}
                                                </p>
                                                <span
                                                    className={`px-3 py-1 rounded-full text-xs font-medium flex-shrink-0 ${
                                                        claim.confidence ===
                                                        "high"
                                                            ? "bg-green-100 text-green-800"
                                                            : claim.confidence ===
                                                              "medium"
                                                            ? "bg-yellow-100 text-yellow-800"
                                                            : "bg-orange-100 text-orange-800"
                                                    }`}
                                                >
                                                    {claim.confidence}
                                                </span>
                                            </div>
                                            <div className="mt-2 text-sm text-slate-500">
                                                {claim.source.title}
                                            </div>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        )}
                    </div>
                )}

                {activeTab === "contradictions" && (
                    <div className="space-y-6">
                        <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
                            <div className="space-y-4">
                                <div>
                                    <label className="block text-sm font-medium text-slate-700 mb-2">
                                        Upload Your Research Paper
                                    </label>
                                    <div className="flex items-center gap-3">
                                        <label className="flex-1 px-4 py-3 border-2 border-dashed border-slate-300 rounded-lg hover:border-blue-400 cursor-pointer transition-colors">
                                            <input
                                                type="file"
                                                onChange={handleFileUpload}
                                                accept=".pdf,.txt"
                                                className="hidden"
                                                disabled={isLoading}
                                            />
                                            <div className="flex items-center gap-3 text-slate-600">
                                                <Upload className="w-5 h-5" />
                                                <span>
                                                    {uploadedFile
                                                        ? uploadedFile.name
                                                        : "Choose PDF or TXT file"}
                                                </span>
                                            </div>
                                        </label>
                                        <button
                                            onClick={
                                                handleContradictionDetection
                                            }
                                            disabled={
                                                isLoading || !uploadedFile
                                            }
                                            className="px-6 py-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed transition-colors flex items-center gap-2"
                                        >
                                            {isLoading ? (
                                                <>
                                                    <Loader2 className="w-5 h-5 animate-spin" />
                                                    Analyzing
                                                </>
                                            ) : (
                                                <>
                                                    <CheckCircle className="w-5 h-5" />
                                                    Detect
                                                </>
                                            )}
                                        </button>
                                    </div>
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-slate-700 mb-2 flex items-center">
                                        Similarity K
                                        <Tooltip text="Number of similar chunks to retrieve for each claim when checking for contradictions" />
                                    </label>
                                    <input
                                        type="number"
                                        value={similarityK}
                                        onChange={(e) =>
                                            setSimilarityK(
                                                parseInt(e.target.value)
                                            )
                                        }
                                        className="w-full px-4 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                                        disabled={isLoading}
                                    />
                                </div>
                            </div>
                        </div>

                        {contradictionsResult && (
                            <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
                                <div className="flex items-center justify-between mb-6">
                                    <h2 className="text-2xl font-light text-slate-800">
                                        Contradictions Found
                                    </h2>
                                    <div className="text-sm text-slate-600">
                                        {
                                            contradictionsResult.contradictions_found
                                        }{" "}
                                        contradictions from{" "}
                                        {contradictionsResult.num_user_claims}{" "}
                                        claims
                                    </div>
                                </div>

                                {contradictionsResult.contradictions_found ===
                                0 ? (
                                    <div className="text-center py-8 text-slate-500">
                                        No contradictions found in existing
                                        literature
                                    </div>
                                ) : (
                                    <div className="space-y-3">
                                        {contradictionsResult.contradictions.map(
                                            (contra, idx) => (
                                                <div
                                                    key={idx}
                                                    onClick={() =>
                                                        setSelectedContradiction(
                                                            contra
                                                        )
                                                    }
                                                    className="p-4 border border-red-200 rounded-lg hover:border-red-400 hover:bg-red-50 cursor-pointer transition-all"
                                                >
                                                    <div className="font-medium text-slate-800 mb-2">
                                                        Your Claim:
                                                    </div>
                                                    <p className="text-slate-700 mb-3">
                                                        {contra.user_claim}
                                                    </p>
                                                    <div className="text-sm text-slate-500">
                                                        Contradicts:{" "}
                                                        {contra.source.title}
                                                    </div>
                                                </div>
                                            )
                                        )}
                                    </div>
                                )}
                            </div>
                        )}
                    </div>
                )}

                {logs.length > 0 && (
                    <div className="mt-6 bg-slate-900 rounded-xl shadow-sm border border-slate-700 p-4">
                        <h3 className="text-sm font-medium text-slate-300 mb-3">
                            Processing Log
                        </h3>
                        <div className="space-y-1 max-h-64 overflow-y-auto font-mono text-xs">
                            {logs.map((log, idx) => (
                                <div key={idx} className="text-slate-300">
                                    {log.text}
                                </div>
                            ))}
                            <div ref={logsEndRef} />
                        </div>
                    </div>
                )}
            </div>

            {selectedClaim && (
                <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center p-4 z-50">
                    <div className="bg-white rounded-xl shadow-2xl max-w-2xl w-full max-h-[80vh] overflow-y-auto">
                        <div className="sticky top-0 bg-white border-b border-slate-200 p-6 flex items-start justify-between">
                            <h3 className="text-xl font-medium text-slate-800 pr-8">
                                Claim Details
                            </h3>
                            <button
                                onClick={() => setSelectedClaim(null)}
                                className="text-slate-400 hover:text-slate-600 transition-colors"
                            >
                                <X className="w-6 h-6" />
                            </button>
                        </div>
                        <div className="p-6 space-y-4">
                            <div>
                                <label className="text-sm font-medium text-slate-500 uppercase tracking-wider">
                                    Claim
                                </label>
                                <p className="mt-2 text-slate-800 text-lg">
                                    {selectedClaim.claim}
                                </p>
                            </div>

                            <div>
                                <label className="text-sm font-medium text-slate-500 uppercase tracking-wider">
                                    Confidence
                                </label>
                                <span
                                    className={`inline-block mt-2 px-3 py-1 rounded-full text-sm font-medium ${
                                        selectedClaim.confidence === "high"
                                            ? "bg-green-100 text-green-800"
                                            : selectedClaim.confidence ===
                                              "medium"
                                            ? "bg-yellow-100 text-yellow-800"
                                            : "bg-orange-100 text-orange-800"
                                    }`}
                                >
                                    {selectedClaim.confidence}
                                </span>
                            </div>

                            <div className="pt-4 border-t border-slate-200">
                                <label className="text-sm font-medium text-slate-500 uppercase tracking-wider">
                                    Source
                                </label>
                                <div className="mt-3 space-y-2">
                                    <div className="flex justify-between">
                                        <span className="text-slate-600">
                                            Title
                                        </span>
                                        <span className="text-slate-800 font-medium text-right max-w-md">
                                            {selectedClaim.source.title}
                                        </span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-600">
                                            Authors
                                        </span>
                                        <span className="text-slate-800 text-right max-w-md">
                                            {selectedClaim.source.authors}
                                        </span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-600">
                                            Year
                                        </span>
                                        <span className="text-slate-800">
                                            {selectedClaim.source.year}
                                        </span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-600">
                                            arXiv ID
                                        </span>
                                        <span className="text-slate-800">
                                            {selectedClaim.source.arxiv_id}
                                        </span>
                                    </div>
                                </div>
                            </div>

                            <div className="pt-4">
                                <a
                                    href={getArxivUrl(
                                        selectedClaim.source.arxiv_id
                                    )}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="inline-flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors"
                                >
                                    View on arXiv
                                    <ExternalLink className="w-4 h-4" />
                                </a>
                            </div>
                        </div>
                    </div>
                </div>
            )}

            {selectedContradiction && (
                <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center p-4 z-50">
                    <div className="bg-white rounded-xl shadow-2xl max-w-2xl w-full max-h-[80vh] overflow-y-auto">
                        <div className="sticky top-0 bg-white border-b border-slate-200 p-6 flex items-start justify-between">
                            <h3 className="text-xl font-medium text-slate-800 pr-8">
                                Contradiction Details
                            </h3>
                            <button
                                onClick={() => setSelectedContradiction(null)}
                                className="text-slate-400 hover:text-slate-600 transition-colors"
                            >
                                <X className="w-6 h-6" />
                            </button>
                        </div>
                        <div className="p-6 space-y-4">
                            <div>
                                <label className="text-sm font-medium text-slate-500 uppercase tracking-wider">
                                    Your Claim
                                </label>
                                <p className="mt-2 text-slate-800 text-lg">
                                    {selectedContradiction.user_claim}
                                </p>
                            </div>

                            <div>
                                <label className="text-sm font-medium text-slate-500 uppercase tracking-wider">
                                    Contradicting Text
                                </label>
                                <p className="mt-2 text-slate-700 bg-red-50 p-4 rounded-lg">
                                    {selectedContradiction.contradicting_text}
                                </p>
                            </div>

                            <div>
                                <label className="text-sm font-medium text-slate-500 uppercase tracking-wider">
                                    Explanation
                                </label>
                                <p className="mt-2 text-slate-700">
                                    {selectedContradiction.explanation}
                                </p>
                            </div>

                            <div className="pt-4 border-t border-slate-200">
                                <label className="text-sm font-medium text-slate-500 uppercase tracking-wider">
                                    Source
                                </label>
                                <div className="mt-3 space-y-2">
                                    <div className="flex justify-between">
                                        <span className="text-slate-600">
                                            Title
                                        </span>
                                        <span className="text-slate-800 font-medium text-right max-w-md">
                                            {selectedContradiction.source.title}
                                        </span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-600">
                                            Year
                                        </span>
                                        <span className="text-slate-800">
                                            {selectedContradiction.source.year}
                                        </span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-600">
                                            arXiv ID
                                        </span>
                                        <span className="text-slate-800">
                                            {
                                                selectedContradiction.source
                                                    .arxiv_id
                                            }
                                        </span>
                                    </div>
                                </div>
                            </div>

                            <div className="pt-4">
                                <a
                                    href={getArxivUrl(
                                        selectedContradiction.source.arxiv_id
                                    )}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="inline-flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors"
                                >
                                    View on arXiv
                                    <ExternalLink className="w-4 h-4" />
                                </a>
                            </div>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}

export default App;
