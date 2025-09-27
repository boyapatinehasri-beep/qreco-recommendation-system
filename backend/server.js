const express = require("express");
const cors = require("cors");
const fs = require("fs");
const { spawn } = require("child_process");

const app = express();
app.use(cors());
app.use(express.json());

// GET: Recommendations
app.get("/recommendations/:retailerId", (req, res) => {
  const retailerId = req.params.retailerId;

  const pythonProcess = spawn("python", ["../ml-engine/recommender.py", retailerId]);

  let result = "";
  pythonProcess.stdout.on("data", (data) => {
    result += data.toString();
  });

  pythonProcess.on("close", () => {
    try {
      const parsed = JSON.parse(result.trim());
      res.json({ recommendations: parsed });
    } catch (err) {
      console.error("JSON Parse Error:", err);
      res.status(500).send({ error: "Failed to parse recommendations" });
    }
  });
});

// POST: Save feedback
app.post("/feedback", (req, res) => {
  try {
    const { retailerId, productId, liked } = req.body;
    
    // Validate input
    if (!retailerId || !productId || typeof liked !== 'boolean') {
      return res.status(400).json({ 
        error: "Invalid input. Please provide retailerId, productId, and liked (boolean)" 
      });
    }
    
    const feedbackFile = path.join(__dirname, '..', 'data', 'feedback.json');

    let feedback = [];
    if (fs.existsSync(feedbackFile)) {
      try {
        feedback = JSON.parse(fs.readFileSync(feedbackFile, 'utf8'));
      } catch (parseError) {
        console.error("Error parsing feedback file:", parseError);
        feedback = [];
      }
    }

    // Add new feedback
    const newFeedback = { 
      retailerId: parseInt(retailerId), 
      productId: parseInt(productId), 
      liked: Boolean(liked), 
      timestamp: new Date().toISOString() 
    };
    
    feedback.push(newFeedback);
    
    // Save feedback
    fs.writeFileSync(feedbackFile, JSON.stringify(feedback, null, 2));
    
    res.json({ 
      message: "✅ Feedback saved successfully",
      feedback: newFeedback
    });
  } catch (error) {
    console.error("Error saving feedback:", error);
    res.status(500).json({ error: "Failed to save feedback" });
  }
});

// Health check endpoint
app.get("/health", (req, res) => {
  res.json({ 
    status: "healthy", 
    timestamp: new Date().toISOString(),
    version: "1.0.0"
  });
});

// Error handling middleware
app.use((err, req, res, next) => {
  console.error("Unhandled error:", err);
  res.status(500).json({ 
    error: "Internal server error",
    message: process.env.NODE_ENV === 'development' ? err.message : 'Something went wrong'
  });
});

// 404 handler
app.use((req, res) => {
  res.status(404).json({ error: "Endpoint not found" });
});

const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  console.log(`🚀 Qwipo B2B Recommendation System Server`);
  console.log(`✅ Server running on http://localhost:${PORT}`);
  console.log(`📊 Health check: http://localhost:${PORT}/health`);
  console.log(`🎯 Frontend: Open frontend/index.html in your browser`);
});
