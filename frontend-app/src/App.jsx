import { useState } from "react"

const API_URL = "http://127.0.0.1:8000"

function App() {
  const [newsText, setNewsText] = useState("")
  const [selectedModel, setSelectedModel] = useState("lstm")
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)

  // ============================
  // Detect News
  // ============================
  const handleDetect = async () => {
    if (!newsText.trim()) {
      alert("Please enter a news article or headline.")
      return
    }

    setLoading(true)
    setResult(null)

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          text: newsText,
          model: selectedModel,
        }),
      })

      if (!response.ok) {
        throw new Error("Prediction request failed")
      }

      const data = await response.json()

      // Convert confidence to one decimal place
      const formatConfidence = (value) =>
        Math.round(value * 1000) / 10

      const lstmPrediction = data.lstm_prediction
      const bertPrediction = data.bert_prediction

      const lstmConfidence = formatConfidence(
        data.lstm_confidence
      )

      const bertConfidence = formatConfidence(
        data.bert_confidence
      )

      // ============================
      // LSTM
      // ============================
      if (selectedModel === "lstm") {
        setResult({
          mode: "single",
          prediction: lstmPrediction,
          confidence: lstmConfidence,
          model: "LSTM",
        })
      }

      // ============================
      // BERT
      // ============================
      else if (selectedModel === "bert") {
        setResult({
          mode: "single",
          prediction: bertPrediction,
          confidence: bertConfidence,
          model: "BERT",
        })
      }

      // ============================
      // BOTH MODELS
      // ============================
      else {
        const modelsAgree =
          lstmPrediction === bertPrediction

        setResult({
          mode: "both",
          prediction: modelsAgree
            ? lstmPrediction
            : "DISAGREE",
          lstmPrediction,
          bertPrediction,
          lstmConfidence,
          bertConfidence,
          modelsAgree,
        })
      }

    } catch (error) {
      console.error(error)
      alert("Could not connect to the backend.")
    } finally {
      setLoading(false)
    }
  }

  // ============================
  // Clear
  // ============================
  const handleClear = () => {
    setNewsText("")
    setResult(null)
  }

  return (
    <div className="min-h-screen bg-slate-950 text-white">

      {/* ================= HEADER ================= */}
      <header className="border-b border-slate-800 bg-slate-950/95">
        <div className="max-w-6xl mx-auto px-6 py-5 flex justify-between items-center">

          <div>
            <h1 className="text-2xl font-bold tracking-tight">
              Fake<span className="text-cyan-400">News</span>
            </h1>

            <p className="text-sm text-slate-400 mt-1">
              AI-Powered News Verification System
            </p>
          </div>

          <div className="px-4 py-2 rounded-full bg-slate-900 border border-slate-700 text-sm text-slate-300">
            LSTM + BERT
          </div>

        </div>
      </header>


      {/* ================= MAIN ================= */}
      <main className="max-w-5xl mx-auto px-6 py-14">

        {/* ================= HERO ================= */}
        <div className="text-center mb-10">

          <p className="text-cyan-400 text-sm font-semibold tracking-[0.25em] mb-3">
            DEEP LEARNING BASED DETECTION
          </p>

          <h2 className="text-5xl font-bold tracking-tight mb-5">
            Is this news
            <span className="text-cyan-400">
              {" "}real or fake?
            </span>
          </h2>

          <p className="text-slate-400 max-w-2xl mx-auto leading-relaxed">
            Analyze news articles using two deep learning approaches,
            LSTM and BERT, and compare their predictions and confidence.
          </p>

        </div>


        {/* ================= INPUT CARD ================= */}
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl">

          {/* Label + Character Count */}
          <div className="flex justify-between items-center mb-3">

            <label className="text-sm font-medium text-slate-300">
              News Article / Headline
            </label>

            <span className="text-xs text-slate-500">
              {newsText.length} characters
            </span>

          </div>


          {/* Textarea */}
          <textarea
            value={newsText}
            onChange={(e) => setNewsText(e.target.value)}
            placeholder="Paste a news headline or complete article here..."
            className="w-full h-52 bg-slate-950 border border-slate-700 rounded-xl p-4 text-white placeholder-slate-500 outline-none focus:border-cyan-400 focus:ring-1 focus:ring-cyan-400 resize-none transition"
          />


          {/* Clear Button */}
          {newsText && (
            <div className="flex justify-end mt-2">

              <button
                onClick={handleClear}
                className="text-xs text-slate-400 hover:text-cyan-400 transition"
              >
                Clear text
              </button>

            </div>
          )}


          {/* ================= MODEL SELECTION ================= */}
          <div className="mt-6">

            <p className="text-sm font-medium text-slate-300 mb-3">
              Select Detection Model
            </p>

            <div className="grid grid-cols-3 gap-3">

              {/* LSTM */}
              <button
                onClick={() => setSelectedModel("lstm")}
                className={`border rounded-xl py-3 font-medium transition ${
                  selectedModel === "lstm"
                    ? "border-cyan-400 bg-cyan-400/10 text-cyan-400"
                    : "border-slate-700 text-slate-300 hover:border-cyan-400"
                }`}
              >
                LSTM
              </button>


              {/* BERT */}
              <button
                onClick={() => setSelectedModel("bert")}
                className={`border rounded-xl py-3 font-medium transition ${
                  selectedModel === "bert"
                    ? "border-cyan-400 bg-cyan-400/10 text-cyan-400"
                    : "border-slate-700 text-slate-300 hover:border-cyan-400"
                }`}
              >
                BERT
              </button>


              {/* Both Models */}
              <button
                onClick={() => setSelectedModel("both")}
                className={`border rounded-xl py-3 font-medium transition ${
                  selectedModel === "both"
                    ? "border-cyan-400 bg-cyan-400/10 text-cyan-400"
                    : "border-slate-700 text-slate-300 hover:border-cyan-400"
                }`}
              >
                Both Models
              </button>

            </div>

          </div>


          {/* ================= DETECT BUTTON ================= */}
          <button
            onClick={handleDetect}
            disabled={loading}
            className="w-full mt-6 bg-cyan-400 hover:bg-cyan-300 disabled:bg-slate-700 disabled:text-slate-400 text-slate-950 font-semibold py-4 rounded-xl transition shadow-lg"
          >
            {loading
              ? "Analyzing with Deep Learning Models..."
              : "🔍 Detect Fake News"}
          </button>

        </div>


        {/* ================= RESULT SECTION ================= */}
        {result && (
          <div className="mt-8">

            {/* ================= BOTH MODELS ================= */}
            {result.mode === "both" && (
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">

                {/* Final Result Header */}
                <div className="flex justify-between items-center mb-6">

                  <div>
                    <p className="text-sm text-slate-400">
                      Combined Detection Result
                    </p>

                    <h3
                      className={`text-4xl font-bold mt-1 ${
                        result.prediction === "FAKE"
                          ? "text-red-400"
                          : result.prediction === "REAL"
                            ? "text-emerald-400"
                            : "text-yellow-400"
                      }`}
                    >
                      {result.prediction}
                    </h3>
                  </div>


                  <div className="text-right">

                    <p className="text-sm text-slate-400">
                      Model Agreement
                    </p>

                    <p
                      className={`text-lg font-semibold mt-1 ${
                        result.modelsAgree
                          ? "text-emerald-400"
                          : "text-yellow-400"
                      }`}
                    >
                      {result.modelsAgree
                        ? "✓ Both Agree"
                        : "⚠ Models Disagree"}
                    </p>

                  </div>

                </div>


                {/* ================= MODEL COMPARISON ================= */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">

                  {/* LSTM CARD */}
                  <div className="bg-slate-950 border border-slate-800 rounded-xl p-5">

                    <div className="flex justify-between items-center mb-4">

                      <div>

                        <p className="text-cyan-400 font-semibold">
                          LSTM
                        </p>

                        <p
                          className={`text-2xl font-bold mt-1 ${
                            result.lstmPrediction === "FAKE"
                              ? "text-red-400"
                              : "text-emerald-400"
                          }`}
                        >
                          {result.lstmPrediction}
                        </p>

                      </div>


                      <div className="text-right">

                        <p className="text-xs text-slate-500">
                          Confidence
                        </p>

                        <p className="text-xl font-bold text-cyan-400">
                          {result.lstmConfidence}%
                        </p>

                      </div>

                    </div>


                    {/* LSTM Confidence Bar */}
                    <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">

                      <div
                        className="h-full bg-cyan-400 rounded-full transition-all duration-700"
                        style={{
                          width: `${result.lstmConfidence}%`,
                        }}
                      />

                    </div>

                  </div>


                  {/* BERT CARD */}
                  <div className="bg-slate-950 border border-slate-800 rounded-xl p-5">

                    <div className="flex justify-between items-center mb-4">

                      <div>

                        <p className="text-cyan-400 font-semibold">
                          BERT
                        </p>

                        <p
                          className={`text-2xl font-bold mt-1 ${
                            result.bertPrediction === "FAKE"
                              ? "text-red-400"
                              : "text-emerald-400"
                          }`}
                        >
                          {result.bertPrediction}
                        </p>

                      </div>


                      <div className="text-right">

                        <p className="text-xs text-slate-500">
                          Confidence
                        </p>

                        <p className="text-xl font-bold text-cyan-400">
                          {result.bertConfidence}%
                        </p>

                      </div>

                    </div>


                    {/* BERT Confidence Bar */}
                    <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">

                      <div
                        className="h-full bg-cyan-400 rounded-full transition-all duration-700"
                        style={{
                          width: `${result.bertConfidence}%`,
                        }}
                      />

                    </div>

                  </div>

                </div>


                {/* ================= EXPLANATION ================= */}
                <div className="mt-6 pt-5 border-t border-slate-800">

                  <p className="text-sm text-slate-400 leading-relaxed">

                    {result.modelsAgree
                      ? `Both LSTM and BERT classified this news as ${result.prediction}. The models produced consistent predictions.`
                      : "LSTM and BERT produced different predictions. This indicates that the models interpret the linguistic patterns differently, so the result should be reviewed carefully."}

                  </p>

                </div>

              </div>
            )}


            {/* ================= SINGLE MODEL ================= */}
            {result.mode === "single" && (
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">

                <div className="flex justify-between items-center mb-6">

                  <div>

                    <p className="text-sm text-slate-400">
                      Detection Result
                    </p>

                    <h3
                      className={`text-4xl font-bold mt-1 ${
                        result.prediction === "FAKE"
                          ? "text-red-400"
                          : "text-emerald-400"
                      }`}
                    >
                      {result.prediction}
                    </h3>

                  </div>


                  <div className="text-right">

                    <p className="text-sm text-slate-400">
                      Confidence
                    </p>

                    <p className="text-2xl font-bold text-cyan-400">
                      {result.confidence}%
                    </p>

                  </div>

                </div>


                {/* Confidence Bar */}
                <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">

                  <div
                    className="h-full bg-cyan-400 rounded-full transition-all duration-700"
                    style={{
                      width: `${result.confidence}%`,
                    }}
                  />

                </div>


                {/* Model Used */}
                <div className="mt-5 pt-5 border-t border-slate-800 flex justify-between text-sm">

                  <span className="text-slate-400">
                    Model Used
                  </span>

                  <span className="text-white font-medium">
                    {result.model}
                  </span>

                </div>

              </div>
            )}

          </div>
        )}


        {/* ================= MODEL INFORMATION ================= */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-6">

          {/* LSTM Information */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">

            <p className="text-cyan-400 font-semibold">
              LSTM
            </p>

            <p className="text-sm text-slate-400 mt-2 leading-relaxed">
              Analyzes sequential patterns and dependencies
              in news text using Long Short-Term Memory networks.
            </p>

          </div>


          {/* BERT Information */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">

            <p className="text-cyan-400 font-semibold">
              BERT
            </p>

            <p className="text-sm text-slate-400 mt-2 leading-relaxed">
              Uses contextual language representations to
              understand relationships between words in the news text.
            </p>

          </div>

        </div>


        {/* ================= FOOTER ================= */}
        <p className="text-center text-xs text-slate-600 mt-8 mb-4">
          This system uses deep learning for automated news classification.
        </p>

      </main>

    </div>
  )
}

export default App