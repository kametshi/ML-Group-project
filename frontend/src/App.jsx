import "./App.css";
import { useState } from "react";

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  const emojiMap = {
    happy: "😀",
    sad: "😢",
    anger: "😡",
    neutral: "😐",
    surprise: "😲",
    fear: "😨",
    disgust: "🤢",
  };

const handleFileChange = (e) => {
  const file = e.target.files[0];

  setImage(file);
  setPreview(URL.createObjectURL(file));
  setResult(null);
};

const handleDrop = (e) => {
  e.preventDefault();
  setDragActive(false);

  const file = e.dataTransfer.files[0];

  if (file) {
    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult(null);
  }
};

const handleDragOver = (e) => {
  e.preventDefault();
  setDragActive(true);
};

const handleDragLeave = () => {
  setDragActive(false);
};

const handlePredict = async () => {
  if (!image) return;

  setLoading(true);

  const formData = new FormData();
  formData.append("file", image);

  const response = await fetch(
    "http://127.0.0.1:8000/predict",
    {
      method: "POST",
      body: formData,
    }
  );

  const data = await response.json();

  setResult(data);
  setLoading(false);
};



  return (
      <div className="app-container">
    <div className="glass">

      <h1 className="title">
        🧠 Emotion Recognition System
      </h1>

      <p className="subtitle">
        Upload a face image and predict emotion using AI
      </p>

      <div
  className={`upload-area ${
    dragActive ? "drag-active" : ""
  }`}
  onDrop={handleDrop}
  onDragOver={handleDragOver}
  onDragLeave={handleDragLeave}
>
  <div className="upload-icon">
    📷
  </div>

  <h3>
    Drag & Drop Image Here
  </h3>

  <p className="upload-hint">
    or click below to upload
  </p>

  <label className="upload-label">
    Upload Image

    <input
      type="file"
      accept="image/*"
      onChange={handleFileChange}
      hidden
    />
  </label>

  {image && (
    <p className="selected-file">
      ✅ {image.name}
    </p>
  )}
</div>

      {preview && (
        <div style={{ marginTop: 20 }}>
          <img
            src={preview}
            alt="preview"
            className="preview-image"
          />
        </div>
      )}

      <br />

      <button
        className="predict-btn"
        onClick={handlePredict}
      >
        Analyze Emotion
      </button>

      {loading && (
        <p>Analyzing...</p>
      )}

      {result && (
        <>
          <hr />

          <div className="result-card">

  <h2>Predicted Emotion</h2>

  <div className="emotion-big">
    {emojiMap[result.label]}
  </div>

  <div className="emotion-label">
    {result.label.toUpperCase()}
  </div>

  <div className="confidence">
    Confidence:
    {" "}
    {(result.top3[0].prob * 100).toFixed(2)}
    %
  </div>

</div>

          <h3>
            Confidence:{" "}
            {(result.top3[0].prob * 100).toFixed(2)}
            %
          </h3>

          <hr />

          <h2>
            All Emotion Probabilities
          </h2>

          {Object.entries(result.probs).map(
            ([emotion, prob]) => (
               <div
      key={emotion}
      className="probability-item"
    >
      <div className="probability-header">

        <span>
          {emojiMap[emotion]}
          {" "}
          {emotion}
        </span>

        <span>
          {(prob * 100).toFixed(2)}%
        </span>

      </div>

      <div className="progress">

        <div
          className="progress-bar"
          style={{
            width: `${prob * 100}%`
          }}
        />

      </div>
    </div>
            )
          )}

          <hr />

          <h2>Top 3 Predictions</h2>

          {result.top3.map(
            (item, index) => (
              <div
  key={index}
  className="top3-item"
>
  #{index + 1}
  {" "}
  {emojiMap[item.label]}
  {" "}
  {item.label}

  {" — "}

  {(item.prob * 100).toFixed(2)}%
</div>
            )
          )}
        </>
      )}
    </div>
      </div>

  );
}

export default App;