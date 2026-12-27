require("dotenv").config();

const path = require("path");
const express = require("express");
const multer = require("multer");
const axios = require("axios");
const FormData = require("form-data");
const cors = require("cors");

const app = express();

const PORT = Number(process.env.PORT) || 5000;
const ML_API_URL = (process.env.ML_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
const MAX_UPLOAD_MB = Number(process.env.MAX_UPLOAD_MB) || 10;
const MAX_UPLOAD_BYTES = Math.floor(MAX_UPLOAD_MB * 1024 * 1024);
const REQUEST_TIMEOUT_MS = Number(process.env.REQUEST_TIMEOUT_MS) || 300000;

const ALLOWED_ORIGINS = (process.env.CORS_ORIGIN || "http://localhost:5173")
    .split(",")
    .map((origin) => origin.trim())
    .filter(Boolean);

const ALLOWED_MIME_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const ALLOWED_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".webp"]);

function hasValidImageSignature(buffer) {
    if (!buffer || buffer.length < 12) return false;
    // JPEG: FF D8 FF
    const isJpeg = buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff;
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    const isPng =
        buffer[0] === 0x89 &&
        buffer[1] === 0x50 &&
        buffer[2] === 0x4e &&
        buffer[3] === 0x47 &&
        buffer[4] === 0x0d &&
        buffer[5] === 0x0a &&
        buffer[6] === 0x1a &&
        buffer[7] === 0x0a;
    // WEBP: "RIFF"...."WEBP"
    const isWebp =
        buffer.subarray(0, 4).toString("ascii") === "RIFF" &&
        buffer.subarray(8, 12).toString("ascii") === "WEBP";
    return isJpeg || isPng || isWebp;
}

// Enable CORS
app.use(
    cors({
        origin: ALLOWED_ORIGINS
    })
);

// Store uploaded image in memory with size and type limits
const upload = multer({
    storage: multer.memoryStorage(),
    limits: {
        fileSize: MAX_UPLOAD_BYTES,
        files: 1
    },
    fileFilter: (req, file, cb) => {
        const ext = path.extname(file.originalname || "").toLowerCase();
        const mime = (file.mimetype || "").toLowerCase();
        if (ALLOWED_MIME_TYPES.has(mime) && (!ext || ALLOWED_EXTENSIONS.has(ext))) {
            return cb(null, true);
        }
        const err = new Error(
            "Unsupported file type. Please upload a PNG, JPG, or WEBP image."
        );
        err.statusCode = 400;
        return cb(err);
    }
});

// Middleware wrapper to convert multer errors into clear HTTP responses
function handleImageUpload(req, res, next) {
    upload.single("image")(req, res, (err) => {
        if (!err) return next();

        if (err instanceof multer.MulterError) {
            if (err.code === "LIMIT_FILE_SIZE") {
                return res.status(413).json({
                    success: false,
                    error: `Image exceeds the maximum allowed size of ${MAX_UPLOAD_MB} MB.`
                });
            }
            return res.status(400).json({
                success: false,
                error: err.message || "Invalid file upload."
            });
        }

        return res.status(err.statusCode || 400).json({
            success: false,
            error: err.message || "Invalid file upload."
        });
    });
}

// Test & health routes
app.get("/", (req, res) => {
    res.json({
        message: "Node backend is running"
    });
});

app.get("/health", (req, res) => {
    res.json({
        status: "ok",
        ml_api_url: ML_API_URL,
        max_upload_mb: MAX_UPLOAD_MB,
        request_timeout_ms: REQUEST_TIMEOUT_MS
    });
});

// OCR route
app.post("/api/extract-text", handleImageUpload, async (req, res) => {
    try {
        if (!req.file) {
            return res.status(400).json({
                success: false,
                error: "No image uploaded. Please attach a PNG, JPG, or WEBP file under the 'image' field."
            });
        }

        if (!req.file.buffer || req.file.buffer.length === 0) {
            return res.status(400).json({
                success: false,
                error: "Uploaded image file is empty."
            });
        }

        if (!hasValidImageSignature(req.file.buffer)) {
            return res.status(400).json({
                success: false,
                error: "Uploaded file contents do not match a valid PNG, JPG, or WEBP image."
            });
        }

        console.log(
            `[OCR] Forwarding ${req.file.originalname} (${req.file.size} bytes) -> ${ML_API_URL}/extract-text`
        );

        const formData = new FormData();
        formData.append("file", req.file.buffer, {
            filename: req.file.originalname,
            contentType: req.file.mimetype
        });

        const response = await axios.post(
            `${ML_API_URL}/extract-text`,
            formData,
            {
                headers: {
                    ...formData.getHeaders()
                },
                timeout: REQUEST_TIMEOUT_MS,
                maxBodyLength: MAX_UPLOAD_BYTES + 1024 * 1024,
                maxContentLength: Infinity
            }
        );

        return res.status(200).json(response.data);
    } catch (error) {
        if (error.code === "ECONNABORTED" || error.code === "ETIMEDOUT") {
            return res.status(504).json({
                success: false,
                error: `OCR service timed out after ${Math.round(REQUEST_TIMEOUT_MS / 1000)}s. Please try again with a smaller or clearer image.`
            });
        }

        if (error.response) {
            const upstreamStatus = error.response.status || 502;
            const upstreamMessage =
                error.response.data?.error ||
                error.response.data?.detail ||
                "ML API failed to process the image.";
            return res.status(upstreamStatus).json({
                success: false,
                error: upstreamMessage
            });
        }

        console.error("[OCR ERROR]", error.message);
        return res.status(502).json({
            success: false,
            error: `Unable to reach the Python ML API at ${ML_API_URL}. Make sure it is running.`
        });
    }
});

// Start server
app.listen(PORT, () => {
    console.log(`Node backend running on http://localhost:${PORT}`);
});
