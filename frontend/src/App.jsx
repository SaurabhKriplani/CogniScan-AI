import { useState, useRef, useMemo, useEffect } from "react";
import "./App.css";

const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:5000").replace(/\/+$/, "");
const MAX_UPLOAD_MB = Number(import.meta.env.VITE_MAX_UPLOAD_MB) || 10;
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
const REQUEST_TIMEOUT_MS = Number(import.meta.env.VITE_REQUEST_TIMEOUT_MS) || 300000;
const ALLOWED_MIME_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

const ENTITY_CONFIG = {
  product_name: { label: "Product Name", category: "Identity" },
  manufacturer: { label: "Manufacturer", category: "Company" },
  address: { label: "Registered Address", category: "Company" },
  net_quantity: { label: "Net Quantity", category: "Specification" },
  mrp: { label: "MRP", category: "Commercial" },
  manufacturing_date: { label: "Mfg. Date", category: "Lifecycle" },
  best_before: { label: "Best Before / Expiry", category: "Lifecycle" },
  customer_care: { label: "Customer Care", category: "Compliance" },
  country_of_origin: { label: "Country of Origin", category: "Compliance" },
};

const FIELD_KEYWORDS = {
  product_name: ["noodles", "product"],
  manufacturer: ["mfd by", "manufactured by", "packed by", "imported by", "mktd by"],
  address: ["regd", "office", "road", "lane", "street", "pin"],
  net_quantity: ["net qty", "net wt", "net quantity", "net weight"],
  mrp: ["mrp", "incl", "taxes", "usp", "unit sale price"],
  manufacturing_date: ["mfd", "mfg", "pkd", "packed on"],
  best_before: ["best before", "use by", "exp", "expiry"],
  customer_care: ["customer care", "consumer care", "toll free", "email", "@", "1800"],
  country_of_origin: ["country of origin", "made in", "origin"],
};

// Sample dataset for testing UI, bounding-box cross-highlighting, and compliance view
const SAMPLE_PRESET = {
  filename: "sample_packaged_label.jpg",
  image_size: { width: 600, height: 400 },
  raw_text:
    "MAGGI 2-MINUTE NOODLES\nMFD BY: NESTLE INDIA LIMITED\nREGD. OFFICE: NEW DELHI 110001\nNET QTY: 70g | MRP: Rs. 14.00 (incl. of all taxes)\nMFD: 10/2024 | BEST BEFORE: 9 MONTHS\nCUSTOMER CARE: 1800 103 1947 wecare@in.nestle.com\nCOUNTRY OF ORIGIN: INDIA",
  cleaned_text:
    "MAGGI 2-MINUTE NOODLES\nMFD BY: NESTLE INDIA LIMITED\nREGD. OFFICE: NEW DELHI 110001\nNET QTY: 70g | MRP: INR 14.00 (incl. of all taxes)\nMFD: 10/2024 | BEST BEFORE: 9 MONTHS\nCUSTOMER CARE: 1800 103 1947 wecare@in.nestle.com\nCOUNTRY OF ORIGIN: INDIA",
  entities: {
    product_name: { status: "PRESENT", value: "MAGGI 2-Minute Noodles" },
    manufacturer: { status: "PRESENT", value: "Nestle India Limited" },
    address: { status: "PRESENT", value: "New Delhi 110001" },
    net_quantity: { status: "PRESENT", value: "70", unit: "g" },
    mrp: { status: "PRESENT", value: "14.00", currency: "INR" },
    manufacturing_date: { status: "PRESENT", value: "10/2024" },
    best_before: { status: "PRESENT", value: "9 Months" },
    customer_care: { status: "PRESENT", value: "1800 103 1947 / wecare@in.nestle.com" },
    country_of_origin: { status: "PRESENT", value: "India" },
  },
  ocr_boxes: [
    { text: "MAGGI 2-MINUTE NOODLES", score: 0.98, x: 36, y: 48, x2: 332, y2: 78 },
    { text: "MFD BY: NESTLE INDIA LIMITED", score: 0.95, x: 36, y: 92, x2: 290, y2: 118 },
    { text: "REGD OFFICE: NEW DELHI 110001", score: 0.89, x: 36, y: 122, x2: 310, y2: 148 },
    { text: "NET QTY: 70g", score: 0.92, x: 36, y: 162, x2: 162, y2: 188 },
    { text: "MRP: Rs. 14.00 (incl. taxes)", score: 0.78, x: 180, y: 162, x2: 398, y2: 188 },
    { text: "MFD: 10/2024", score: 0.82, x: 36, y: 202, x2: 155, y2: 228 },
    { text: "BEST BEFORE: 9 MONTHS", score: 0.88, x: 175, y: 202, x2: 392, y2: 228 },
    { text: "CUSTOMER CARE: 1800 103 1947", score: 0.56, x: 36, y: 242, x2: 312, y2: 268 },
    { text: "COUNTRY OF ORIGIN: INDIA", score: 0.97, x: 36, y: 282, x2: 274, y2: 308 },
  ],
  compliance: {
    overall_status: "FAIL",
    completeness_score: 80.0,
    passed: 8,
    failed: 2,
    not_applicable: 0,
    total_applicable: 10,
    total_rules: 10,
    uncertain_rules_count: 1,
    rules: [
      { id: "rule_6_1_a_name", citation: "Rule 6(1)(a)", label: "Manufacturer / Packer / Importer Name", field: "manufacturer", status: "pass", reason: "Name of manufacturer/packer/importer is declared.", evidence: "Nestle India Limited", uncertain: false, note: null },
      { id: "rule_6_1_a_address", citation: "Rule 6(1)(a)", label: "Manufacturer / Packer / Importer Address", field: "address", status: "pass", reason: "Registered address is declared. (Includes PIN code.)", evidence: "New Delhi 110001", uncertain: false, note: null },
      { id: "rule_6_1_b_product_name", citation: "Rule 6(1)(b)", label: "Common / Generic Product Name", field: "product_name", status: "pass", reason: "Product name is declared.", evidence: "MAGGI 2-Minute Noodles", uncertain: false, note: null },
      { id: "rule_6_1_c_net_quantity", citation: "Rule 6(1)(c)", label: "Net Quantity & Standard Unit", field: "net_quantity", status: "pass", reason: "Valid net quantity (70 g) declared.", evidence: "70 g", uncertain: false, note: null },
      { id: "rule_6_1_e_mrp", citation: "Rule 6(1)(e)", label: "MRP (Inclusive of All Taxes)", field: "mrp", status: "pass", reason: "MRP INR 14 declared in Indian currency with tax-inclusive wording.", evidence: "INR 14.00", uncertain: false, note: null },
      { id: "rule_6_11_unit_sale_price", citation: "Rule 6(11)", label: "Unit Sale Price (USP)", field: "mrp", status: "fail", reason: "Unit sale price declaration not detected in label text (expected per g).", evidence: null, uncertain: true, note: "Demo preset omits USP to illustrate a failed compliance rule." },
      { id: "rule_6_1_d_mfg_date", citation: "Rule 6(1)(d)", label: "Month & Year of Manufacture", field: "manufacturing_date", status: "pass", reason: "Valid manufacture/packing/import date format detected.", evidence: "10/2024", uncertain: false, note: null },
      { id: "rule_6_1_da_best_before", citation: "Rule 6(1)(da)", label: "Best Before / Use By Date", field: "best_before", status: "pass", reason: "Valid best before / shelf-life declaration detected.", evidence: "9 Months", uncertain: false, note: null },
      { id: "rule_6_2_consumer_care", citation: "Rule 6(2)", label: "Consumer Care Details", field: "customer_care", status: "fail", reason: "Missing consumer care email address.", evidence: "1800 103 1947", uncertain: false, note: "Sample label preview image intentionally omits the email line to demonstrate highlighting." },
      { id: "rule_6_1_aa_country_of_origin", citation: "Rule 6(1)(aa)", label: "Country of Origin (Imports)", field: "country_of_origin", status: "pass", reason: "Country of origin is declared.", evidence: "India", uncertain: false, note: null },
    ],
    disclaimer: "Sample preview dataset for UI demonstration only (not measured evaluation data). Deterministic check against Legal Metrology (Packaged Commodities) Rules, 2011.",
  },
};

function normalizeToken(str) {
  return String(str || "")
    .toLowerCase()
    .replace(/₹/g, "inr")
    .replace(/\brs\.?/g, "inr")
    .replace(/[^a-z0-9@./]+/g, " ")
    .trim();
}

function mapBoxToField(boxText, entities) {
  if (!boxText || !entities) return null;
  const normBox = normalizeToken(boxText);
  if (normBox.length < 2) return null;
  const boxTokens = normBox.split(" ").filter((t) => t.length >= 2);

  let bestField = null;
  let bestScore = 0;

  for (const fieldKey of Object.keys(ENTITY_CONFIG)) {
    const item = entities[fieldKey];
    let score = 0;

    if (item && item.value) {
      const valueParts = [item.value, item.unit, item.currency].filter(Boolean).join(" ");
      const normVal = normalizeToken(valueParts);
      if (normVal && (normBox.includes(normVal) || (normBox.length >= 4 && normVal.includes(normBox)))) {
        score += 5;
      }
      const valTokens = new Set(normVal.split(" ").filter((t) => t.length >= 2));
      for (const t of boxTokens) {
        if (valTokens.has(t)) score += 1;
      }
    }

    const keywords = FIELD_KEYWORDS[fieldKey] || [];
    for (const kw of keywords) {
      if (normBox.includes(kw)) {
        score += 2;
      }
    }

    if (score > bestScore) {
      bestScore = score;
      bestField = fieldKey;
    }
  }

  return bestScore >= 2 ? bestField : null;
}

function confidenceColorVar(score) {
  if (score >= 0.85) return "var(--box-high)";
  if (score >= 0.6) return "var(--box-mid)";
  return "var(--box-low)";
}

function getBoxBounds(box) {
  if (Array.isArray(box.poly) && box.poly.length >= 3) {
    const xs = box.poly.map((p) => p[0]);
    const ys = box.poly.map((p) => p[1]);
    return {
      x: Math.min(...xs),
      y: Math.min(...ys),
      width: Math.max(1, Math.max(...xs) - Math.min(...xs)),
      height: Math.max(1, Math.max(...ys) - Math.min(...ys)),
      points: box.poly.map((p) => `${p[0]},${p[1]}`).join(" "),
    };
  }
  const x = box.x || 0;
  const y = box.y || 0;
  const x2 = box.x2 ?? x + 40;
  const y2 = box.y2 ?? y + 16;
  return {
    x,
    y,
    width: Math.max(1, x2 - x),
    height: Math.max(1, y2 - y),
    points: null,
  };
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [naturalSize, setNaturalSize] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [extractedData, setExtractedData] = useState(null);
  const [activeTab, setActiveTab] = useState("entities");
  const [isDragActive, setIsDragActive] = useState(false);
  const [toastMessage, setToastMessage] = useState("");
  const [theme, setTheme] = useState("dark");

  const [showBoxes, setShowBoxes] = useState(true);
  const [activeField, setActiveField] = useState(null);
  const [activeBoxIdx, setActiveBoxIdx] = useState(null);
  const [complianceFilter, setComplianceFilter] = useState("all");

  const fileInputRef = useRef(null);
  const entityRefs = useRef({});
  const ruleRefs = useRef({});

  const showToast = (msg) => {
    setToastMessage(msg);
    setTimeout(() => setToastMessage(""), 2400);
  };

  const handleCopy = (content, label = "Content", event = null) => {
    if (event) event.stopPropagation();
    if (!content) return;
    navigator.clipboard.writeText(content);
    showToast(`Copied ${label}`);
  };

  const clearSelection = () => {
    setActiveField(null);
    setActiveBoxIdx(null);
  };

  const processSelectedFile = (selectedFile) => {
    if (!selectedFile) return;

    if (!ALLOWED_MIME_TYPES.has(selectedFile.type)) {
      setError("Unsupported file type. Please choose a PNG, JPG, or WEBP image.");
      return;
    }
    if (selectedFile.size === 0) {
      setError("Selected file is empty. Please choose a valid image.");
      return;
    }
    if (selectedFile.size > MAX_UPLOAD_BYTES) {
      setError(`Image exceeds the maximum allowed size of ${MAX_UPLOAD_MB} MB.`);
      return;
    }

    setFile(selectedFile);
    setError("");
    setExtractedData(null);
    setNaturalSize(null);
    clearSelection();
    setPreview(URL.createObjectURL(selectedFile));
  };

  const handleFileChange = (e) => processSelectedFile(e.target.files?.[0]);

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragActive(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragActive(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragActive(false);
    processSelectedFile(e.dataTransfer.files?.[0]);
  };

  const handleReset = () => {
    setFile(null);
    setPreview(null);
    setNaturalSize(null);
    setExtractedData(null);
    setError("");
    clearSelection();
    setComplianceFilter("all");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleLoadSample = () => {
    handleReset();
    const svgSample = `data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400" viewBox="0 0 600 400"><rect width="600" height="400" fill="%230F1514"/><rect x="18" y="18" width="564" height="364" rx="10" fill="%23131A19" stroke="%2324302E" stroke-width="2"/><text x="40" y="70" fill="%23F1F5F4" font-family="sans-serif" font-size="21" font-weight="bold">MAGGI 2-MINUTE NOODLES</text><text x="40" y="110" fill="%239DADA9" font-family="sans-serif" font-size="14">MFD BY: NESTLE INDIA LIMITED</text><text x="40" y="140" fill="%239DADA9" font-family="sans-serif" font-size="14">REGD OFFICE: NEW DELHI 110001</text><text x="40" y="180" fill="%232DD4BF" font-family="sans-serif" font-size="14" font-weight="bold">NET QTY: 70g   |   MRP: Rs. 14.00 (incl. taxes)</text><text x="40" y="220" fill="%239DADA9" font-family="sans-serif" font-size="14">MFD: 10/2024   |   BEST BEFORE: 9 MONTHS</text><text x="40" y="260" fill="%239DADA9" font-family="sans-serif" font-size="14">CUSTOMER CARE: 1800 103 1947</text><text x="40" y="300" fill="%232DD4BF" font-family="sans-serif" font-size="14">COUNTRY OF ORIGIN: INDIA</text></svg>`;
    setPreview(svgSample);
    setNaturalSize({ width: 600, height: 400 });
    setFile({ name: SAMPLE_PRESET.filename, size: 48200 });
    setExtractedData(SAMPLE_PRESET);
    setActiveTab("entities");
    showToast("Loaded sample commodity label");
  };

  const handleExtractText = async () => {
    if (!file) {
      setError("Please select or drop an image first.");
      return;
    }

    setLoading(true);
    setError("");
    setExtractedData(null);
    clearSelection();

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const formData = new FormData();
      formData.append("image", file);

      const response = await fetch(`${API_URL}/api/extract-text`, {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });

      const contentType = response.headers.get("content-type") || "";
      const data = contentType.includes("application/json")
        ? await response.json()
        : { success: false, error: `Unexpected server response (HTTP ${response.status}).` };

      if (!response.ok || data.success === false) {
        throw new Error(data.error || `Failed to process image (HTTP ${response.status}).`);
      }

      setExtractedData({
        filename: data.filename || file.name,
        raw_text: data.raw_text || "",
        cleaned_text: data.cleaned_text || data.text || "",
        entities: data.entities || {},
        compliance: data.compliance || null,
        ocr_boxes: Array.isArray(data.ocr_boxes) ? data.ocr_boxes : [],
        image_size: data.image_size || null,
        timings: data.timings || null,
      });
      setComplianceFilter("all");
      showToast("Extraction completed");
    } catch (err) {
      console.error(err);
      if (err.name === "AbortError") {
        setError(`Request timed out after ${Math.round(REQUEST_TIMEOUT_MS / 1000)}s. Please try again with a smaller or clearer image.`);
      } else if (err instanceof TypeError) {
        setError(`Failed to connect to OCR backend at ${API_URL}. Ensure the Node and Python servers are running.`);
      } else {
        setError(err.message || "Failed to process image through OCR pipeline.");
      }
    } finally {
      clearTimeout(timeoutId);
      setLoading(false);
    }
  };

  const handleDownloadJSON = () => {
    if (!extractedData) return;
    const blob = new Blob([JSON.stringify(extractedData, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${extractedData.filename || "ocr_result"}_analysis.json`;
    link.click();
    URL.revokeObjectURL(url);
    showToast("Downloaded JSON report");
  };

  // Annotate OCR boxes with mapped entity keys for two-way highlighting
  const mappedBoxes = useMemo(() => {
    if (!extractedData?.ocr_boxes?.length) return [];
    return extractedData.ocr_boxes.map((box, index) => ({
      ...box,
      index,
      fieldKey: mapBoxToField(box.text, extractedData.entities),
      bounds: getBoxBounds(box),
    }));
  }, [extractedData]);

  const boxCountsByField = useMemo(() => {
    const counts = {};
    for (const box of mappedBoxes) {
      if (box.fieldKey) {
        counts[box.fieldKey] = (counts[box.fieldKey] || 0) + 1;
      }
    }
    return counts;
  }, [mappedBoxes]);

  const viewBoxSize = extractedData?.image_size || naturalSize;

  const handleBoxClick = (box) => {
    if (activeBoxIdx === box.index) {
      clearSelection();
      return;
    }
    setActiveBoxIdx(box.index);
    setActiveField(box.fieldKey || null);
    if (box.fieldKey && activeTab !== "entities" && activeTab !== "compliance") {
      setActiveTab("entities");
    }
  };

  const handleFieldClick = (fieldKey) => {
    if (activeField === fieldKey) {
      clearSelection();
      return;
    }
    setActiveField(fieldKey);
    const firstMatch = mappedBoxes.find((b) => b.fieldKey === fieldKey);
    setActiveBoxIdx(firstMatch ? firstMatch.index : null);
  };

  // Scroll linked card into view when clicking a bounding box
  useEffect(() => {
    if (!activeField) return;
    if (activeTab === "entities" && entityRefs.current[activeField]) {
      entityRefs.current[activeField].scrollIntoView({ behavior: "smooth", block: "nearest" });
    } else if (activeTab === "compliance" && ruleRefs.current[activeField]) {
      ruleRefs.current[activeField].scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [activeField, activeTab]);

  const selectedBox = activeBoxIdx !== null ? mappedBoxes[activeBoxIdx] || null : null;

  const entityKeys = extractedData?.entities ? Object.keys(extractedData.entities) : [];
  const presentEntitiesCount = entityKeys.filter(
    (k) => extractedData.entities[k]?.status === "PRESENT"
  ).length;

  const compliance = extractedData?.compliance || null;
  const filteredRules = useMemo(() => {
    if (!compliance?.rules) return [];
    if (complianceFilter === "all") return compliance.rules;
    if (complianceFilter === "uncertain") return compliance.rules.filter((r) => r.uncertain);
    return compliance.rules.filter((r) => r.status === complianceFilter);
  }, [compliance, complianceFilter]);

  return (
    <div className={`app-root ${theme === "light" ? "app-theme-light" : ""}`}>
      {/* Header */}
      <header className="navbar">
        <div className="brand-wrap">
          <div className="brand-icon" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4">
              <path d="M4 7V4h3M20 7V4h-3M4 17v3h3M20 17v3h-3" />
              <circle cx="12" cy="12" r="3" />
            </svg>
          </div>
          <div className="brand-titles">
            <div className="brand-name">
              CogniScan AI
              <span className="brand-tag">LMPC Studio</span>
            </div>
            <div className="brand-sub">PaddleOCR + Qwen + Deterministic Compliance</div>
          </div>
        </div>

        <div className="nav-actions">
          <div className="engine-badge">
            <span className="pulse-dot" />
            <span>Pipeline Ready</span>
          </div>
          <button
            className="btn-icon"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            title={`Switch to ${theme === "dark" ? "Light" : "Dark"} mode`}
            aria-label="Toggle theme"
          >
            {theme === "dark" ? (
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="5" />
                <line x1="12" y1="1" x2="12" y2="3" />
                <line x1="12" y1="21" x2="12" y2="23" />
                <line x1="4.22" y1="4.22" x2="5.64" y2="5.64" />
                <line x1="18.36" y1="18.36" x2="19.78" y2="19.78" />
                <line x1="1" y1="12" x2="3" y2="12" />
                <line x1="21" y1="12" x2="23" y2="12" />
                <line x1="4.22" y1="19.78" x2="5.64" y2="18.36" />
                <line x1="18.36" y1="5.64" x2="19.78" y2="4.22" />
              </svg>
            ) : (
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
              </svg>
            )}
          </button>
        </div>
      </header>

      {/* Intro */}
      <section className="hero-banner">
        <div className="hero-badge">Indian Legal Metrology (Packaged Commodities)</div>
        <h1 className="hero-title">Commodity Label OCR &amp; Compliance Inspector</h1>
        <p className="hero-description">
          Inspect OCR bounding boxes by confidence, extract 9 structured declarations, and verify labels against deterministic Legal Metrology rules.
        </p>
      </section>

      {/* Main Workspace */}
      <main className="studio-grid">
        {/* Left Pane: Upload & Interactive Bounding-Box Canvas */}
        <section className="card intake-pane">
          <div className="pane-header">
            <div>
              <div className="pane-title">Document Intake</div>
              <div className="pane-subtitle">PNG, JPG, or WEBP up to {MAX_UPLOAD_MB} MB</div>
            </div>
            {preview && (
              <button className="btn-remove" onClick={handleReset}>
                Reset
              </button>
            )}
          </div>

          <div
            className={`dropzone ${isDragActive ? "drag-active" : ""}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              className="file-input-hidden"
              onChange={handleFileChange}
            />
            <div className="dropzone-icon">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9">
                <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                <circle cx="8.5" cy="8.5" r="1.5" />
                <polyline points="21 15 16 10 5 21" />
              </svg>
            </div>
            <div className="dropzone-prompt">
              {isDragActive ? "Drop image to load" : "Click to browse or drag & drop"}
            </div>
            <div className="dropzone-hint">Clear, flat photos give the best OCR accuracy</div>
            <div className="format-tags">
              <span className="format-tag">PNG</span>
              <span className="format-tag">JPG</span>
              <span className="format-tag">WEBP</span>
            </div>
          </div>

          <div className="sample-bar">
            <span className="sample-text">Preview UI &amp; bounding boxes</span>
            <button className="btn-sample" type="button" onClick={handleLoadSample}>
              Load Sample Label &rarr;
            </button>
          </div>

          {preview && (
            <div className="preview-container">
              {mappedBoxes.length > 0 && (
                <div className="bbox-toolbar">
                  <label className="bbox-toggle">
                    <input
                      type="checkbox"
                      checked={showBoxes}
                      onChange={(e) => setShowBoxes(e.target.checked)}
                    />
                    <span>OCR Boxes ({mappedBoxes.length})</span>
                  </label>
                  <div className="bbox-legend" aria-label="Confidence legend">
                    <span className="legend-item">
                      <span className="legend-dot" style={{ backgroundColor: "var(--box-high)" }} />
                      &ge;85%
                    </span>
                    <span className="legend-item">
                      <span className="legend-dot" style={{ backgroundColor: "var(--box-mid)" }} />
                      60-84%
                    </span>
                    <span className="legend-item">
                      <span className="legend-dot" style={{ backgroundColor: "var(--box-low)" }} />
                      &lt;60%
                    </span>
                  </div>
                </div>
              )}

              <div className="preview-media-box">
                <div className="preview-stage">
                  <img
                    src={preview}
                    alt="Uploaded commodity label"
                    onLoad={(e) =>
                      setNaturalSize({
                        width: e.currentTarget.naturalWidth,
                        height: e.currentTarget.naturalHeight,
                      })
                    }
                  />
                  {loading && <div className="scan-overlay" />}

                  {!loading && showBoxes && mappedBoxes.length > 0 && viewBoxSize && (
                    <svg
                      className="bbox-svg-overlay"
                      viewBox={`0 0 ${viewBoxSize.width} ${viewBoxSize.height}`}
                      preserveAspectRatio="xMidYMid meet"
                      aria-label="OCR bounding boxes"
                    >
                      {mappedBoxes.map((box) => {
                        const stroke = confidenceColorVar(box.score);
                        const isSelected = activeBoxIdx === box.index;
                        const matchesField = Boolean(activeField && box.fieldKey === activeField);
                        const isHighlighted = isSelected || matchesField;
                        const hasSelection = activeField !== null || activeBoxIdx !== null;
                        const isDimmed = hasSelection && !isHighlighted;
                        const className = `bbox-shape ${isHighlighted ? "highlighted" : ""} ${isDimmed ? "dimmed" : ""}`;
                        const strokeWidth = isHighlighted ? 3.5 : 2;
                        const fillOpacity = isHighlighted ? 0.3 : 0.12;
                        const titleText = `${box.text} (${Math.round(box.score * 100)}%)${
                          box.fieldKey ? ` -> ${ENTITY_CONFIG[box.fieldKey]?.label}` : ""
                        }`;

                        return box.bounds.points ? (
                          <polygon
                            key={box.index}
                            points={box.bounds.points}
                            className={className}
                            stroke={stroke}
                            fill={stroke}
                            fillOpacity={fillOpacity}
                            strokeWidth={strokeWidth}
                            vectorEffect="non-scaling-stroke"
                            onClick={() => handleBoxClick(box)}
                          >
                            <title>{titleText}</title>
                          </polygon>
                        ) : (
                          <rect
                            key={box.index}
                            x={box.bounds.x}
                            y={box.bounds.y}
                            width={box.bounds.width}
                            height={box.bounds.height}
                            className={className}
                            stroke={stroke}
                            fill={stroke}
                            fillOpacity={fillOpacity}
                            strokeWidth={strokeWidth}
                            vectorEffect="non-scaling-stroke"
                            onClick={() => handleBoxClick(box)}
                          >
                            <title>{titleText}</title>
                          </rect>
                        );
                      })}
                    </svg>
                  )}
                </div>
              </div>

              {selectedBox && (
                <div className="selected-box-bar">
                  <span className="selected-box-text">{selectedBox.text}</span>
                  <div className="selected-box-meta">
                    <span className="status-pill status-present">
                      {Math.round(selectedBox.score * 100)}%
                    </span>
                    <span className="status-pill status-missing">
                      {selectedBox.fieldKey
                        ? ENTITY_CONFIG[selectedBox.fieldKey]?.label
                        : "Unmapped"}
                    </span>
                  </div>
                </div>
              )}

              <div className="preview-meta-bar">
                <div className="meta-file-info">
                  <span className="meta-name">{file?.name || "Uploaded Document"}</span>
                  {file?.size && <span>&bull; {(file.size / 1024).toFixed(1)} KB</span>}
                </div>
                <button className="btn-remove" onClick={handleReset}>
                  Remove
                </button>
              </div>
            </div>
          )}

          <button
            className="btn-primary-action"
            onClick={handleExtractText}
            disabled={loading || !file}
          >
            {loading ? (
              <>
                <div className="spinner" />
                <span>Running OCR &amp; Analysis...</span>
              </>
            ) : (
              <span>Extract &amp; Analyze Label</span>
            )}
          </button>

          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
            </div>
          )}
        </section>

        {/* Right Pane: Results Inspector */}
        <section className="card output-pane">
          {loading ? (
            <div className="processing-inspector">
              <div className="processing-radar" />
              <div className="processing-title">Analyzing Commodity Label</div>
              <div className="processing-subtitle">
                Running PaddleOCR geometry detection, LLM normalization, and deterministic Legal Metrology checks.
              </div>
            </div>
          ) : !extractedData ? (
            <div className="empty-inspector">
              <div className="empty-icon-wrap">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <polyline points="14 2 14 8 20 8" />
                  <line x1="16" y1="13" x2="8" y2="13" />
                  <line x1="16" y1="17" x2="8" y2="17" />
                </svg>
              </div>
              <div className="empty-title">Awaiting Label Input</div>
              <div className="empty-desc">
                Upload a packaged commodity label or load the sample preset to inspect interactive OCR boxes, extracted entities, and compliance results.
              </div>
              <div className="workflow-steps">
                <div className="workflow-step">
                  <div className="step-num">Step 01</div>
                  <div className="step-title">PaddleOCR Layout</div>
                  <div className="step-desc">Multi-column reading order with per-box confidence scores</div>
                </div>
                <div className="workflow-step">
                  <div className="step-num">Step 02</div>
                  <div className="step-title">Schema Extraction</div>
                  <div className="step-desc">Pydantic-validated JSON across 9 mandatory label fields</div>
                </div>
                <div className="workflow-step">
                  <div className="step-num">Step 03</div>
                  <div className="step-title">LMPC Rules Check</div>
                  <div className="step-desc">Deterministic Python pass/fail scoring with rule citations</div>
                </div>
              </div>
            </div>
          ) : (
            <div>
              <div className="results-header">
                <div className="results-title-group">
                  <h2 className="results-heading">Inspector</h2>
                  <span className="badge-success">
                    {presentEntitiesCount} / {entityKeys.length || 9} fields detected
                  </span>
                </div>
                <div className="results-toolbar">
                  {(activeField || activeBoxIdx !== null) && (
                    <button className="btn-secondary" onClick={clearSelection}>
                      Clear Selection
                    </button>
                  )}
                  <button
                    className="btn-secondary"
                    onClick={() => handleCopy(extractedData.cleaned_text, "Cleaned Text")}
                  >
                    Copy Text
                  </button>
                  <button className="btn-secondary" onClick={handleDownloadJSON}>
                    Export JSON
                  </button>
                </div>
              </div>

              {/* Compliance Summary Strip */}
              {compliance && (
                <div className="compliance-summary-strip">
                  <span
                    className={`overall-pill ${
                      compliance.overall_status === "PASS" ? "overall-pass" : "overall-fail"
                    }`}
                  >
                    {compliance.overall_status}
                  </span>
                  <div className="score-bar-block">
                    <div className="score-bar-label">
                      <span>LMPC Completeness Score</span>
                      <strong>{compliance.completeness_score}%</strong>
                    </div>
                    <div className="score-track">
                      <div
                        className={`score-fill ${compliance.failed > 0 ? "has-fail" : ""}`}
                        style={{ width: `${Math.min(100, Math.max(0, compliance.completeness_score))}%` }}
                      />
                    </div>
                  </div>
                  <div className="summary-counts">
                    <span className="count-chip pass">{compliance.passed} pass</span>
                    <span className="count-chip fail">{compliance.failed} fail</span>
                    <span className="count-chip">{compliance.not_applicable} n/a</span>
                    {compliance.uncertain_rules_count > 0 && (
                      <span className="count-chip warn">{compliance.uncertain_rules_count} review</span>
                    )}
                  </div>
                </div>
              )}

              {/* Per-Stage Timings */}
              {extractedData.timings && (
                <div className="timings-strip">
                  <span>Preprocess: <strong>{extractedData.timings.preprocessing_s}s</strong></span>
                  <span>OCR: <strong>{extractedData.timings.ocr_s}s</strong></span>
                  <span>LLM: <strong>{extractedData.timings.llm_s}s</strong></span>
                  <span>Total: <strong>{extractedData.timings.total_s}s</strong></span>
                </div>
              )}

              {/* Tabs */}
              <div className="tabs-nav" role="tablist">
                <button
                  role="tab"
                  aria-selected={activeTab === "entities"}
                  className={`tab-btn ${activeTab === "entities" ? "active" : ""}`}
                  onClick={() => setActiveTab("entities")}
                >
                  Entities
                </button>
                <button
                  role="tab"
                  aria-selected={activeTab === "compliance"}
                  className={`tab-btn ${activeTab === "compliance" ? "active" : ""}`}
                  onClick={() => setActiveTab("compliance")}
                >
                  Compliance
                  {compliance && (
                    <span className={`tab-badge ${compliance.failed === 0 ? "ok" : ""}`}>
                      {compliance.failed === 0 ? "OK" : `${compliance.failed} fail`}
                    </span>
                  )}
                </button>
                <button
                  role="tab"
                  aria-selected={activeTab === "cleaned"}
                  className={`tab-btn ${activeTab === "cleaned" ? "active" : ""}`}
                  onClick={() => setActiveTab("cleaned")}
                >
                  Cleaned Text
                </button>
                <button
                  role="tab"
                  aria-selected={activeTab === "raw"}
                  className={`tab-btn ${activeTab === "raw" ? "active" : ""}`}
                  onClick={() => setActiveTab("raw")}
                >
                  Raw OCR
                </button>
                <button
                  role="tab"
                  aria-selected={activeTab === "json"}
                  className={`tab-btn ${activeTab === "json" ? "active" : ""}`}
                  onClick={() => setActiveTab("json")}
                >
                  JSON
                </button>
              </div>

              {/* Tab: Entities */}
              {activeTab === "entities" && (
                <div>
                  {mappedBoxes.length > 0 && (
                    <div className="interaction-hint">
                      Click any field card or OCR box on the image to cross-highlight linked text.
                    </div>
                  )}
                  <div className="entities-grid">
                    {Object.entries(ENTITY_CONFIG).map(([key, config]) => {
                      const item = extractedData.entities?.[key] || { status: "MISSING", value: null };
                      const isPresent = item.status === "PRESENT";
                      const isValueMissing = item.status === "VALUE_MISSING";
                      const statusClass = isPresent
                        ? "status-present"
                        : isValueMissing
                          ? "status-value-missing"
                          : "status-missing";
                      const statusLabel = isPresent
                        ? "Present"
                        : isValueMissing
                          ? "Value Missing"
                          : "Missing";
                      const linkedCount = boxCountsByField[key] || 0;

                      return (
                        <div
                          key={key}
                          ref={(el) => {
                            entityRefs.current[key] = el;
                          }}
                          className={`entity-card ${activeField === key ? "active" : ""}`}
                          onClick={() => handleFieldClick(key)}
                        >
                          <div className="entity-card-header">
                            <span className="entity-title">{config.label}</span>
                            <span className={`status-pill ${statusClass}`}>{statusLabel}</span>
                          </div>
                          <div className="entity-value-wrap">
                            <div className={`entity-value ${!item.value ? "empty-val" : ""}`}>
                              {item.value ? (
                                <>
                                  {key === "mrp" && item.currency && <span>{item.currency} </span>}
                                  <span>{item.value}</span>
                                  {item.unit && <span className="entity-unit-badge"> {item.unit}</span>}
                                </>
                              ) : (
                                <span>Not declared on label</span>
                              )}
                            </div>
                            {item.value && (
                              <button
                                className="btn-copy-mini"
                                onClick={(e) => handleCopy(item.value, config.label, e)}
                                title={`Copy ${config.label}`}
                                aria-label={`Copy ${config.label}`}
                              >
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                  <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
                                  <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
                                </svg>
                              </button>
                            )}
                          </div>
                          <div className="entity-foot">
                            <span>{config.category}</span>
                            {linkedCount > 0 && <span>{linkedCount} box{linkedCount > 1 ? "es" : ""}</span>}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Tab: Compliance */}
              {activeTab === "compliance" && (
                <div>
                  {!compliance ? (
                    <div className="compliance-disclaimer">
                      No compliance report returned. Restart the updated Python ML API to enable deterministic Legal Metrology rule checks.
                    </div>
                  ) : (
                    <>
                      <div className="filter-pills">
                        {[
                          { id: "all", label: `All (${compliance.total_rules})` },
                          { id: "fail", label: `Fail (${compliance.failed})` },
                          { id: "pass", label: `Pass (${compliance.passed})` },
                          { id: "not_applicable", label: `N/A (${compliance.not_applicable})` },
                          { id: "uncertain", label: `Review (${compliance.uncertain_rules_count})` },
                        ].map((f) => (
                          <button
                            key={f.id}
                            className={`filter-pill ${complianceFilter === f.id ? "active" : ""}`}
                            onClick={() => setComplianceFilter(f.id)}
                          >
                            {f.label}
                          </button>
                        ))}
                      </div>

                      <div className="rules-list">
                        {filteredRules.map((rule) => {
                          const pillClass =
                            rule.status === "pass"
                              ? "status-present"
                              : rule.status === "fail"
                                ? "status-fail"
                                : "status-missing";
                          const pillLabel =
                            rule.status === "not_applicable" ? "N/A" : rule.status;

                          return (
                            <div
                              key={rule.id}
                              ref={(el) => {
                                if (rule.field && !ruleRefs.current[rule.field]) {
                                  ruleRefs.current[rule.field] = el;
                                }
                              }}
                              className={`rule-card ${rule.status} ${activeField === rule.field ? "active" : ""}`}
                              onClick={() => rule.field && handleFieldClick(rule.field)}
                            >
                              <div className="rule-card-top">
                                <div className="rule-heading">
                                  <span className="rule-citation">{rule.citation}</span>
                                  <span className="rule-label">{rule.label}</span>
                                </div>
                                <div className="rule-badges">
                                  {rule.uncertain && (
                                    <span className="status-pill status-value-missing">Review</span>
                                  )}
                                  <span className={`status-pill ${pillClass}`}>{pillLabel}</span>
                                </div>
                              </div>
                              <div className="rule-reason">{rule.reason}</div>
                              {rule.evidence && <div className="rule-evidence">{rule.evidence}</div>}
                              {rule.note && <div className="rule-note">{rule.note}</div>}
                            </div>
                          );
                        })}
                        {filteredRules.length === 0 && (
                          <div className="compliance-disclaimer">No rules match this filter.</div>
                        )}
                      </div>

                      {compliance.disclaimer && (
                        <div className="compliance-disclaimer">{compliance.disclaimer}</div>
                      )}
                    </>
                  )}
                </div>
              )}

              {/* Tab: Cleaned Text */}
              {activeTab === "cleaned" && (
                <div className="text-view-container">
                  <div className="text-meta-strip">
                    <span>Normalized multi-column OCR text</span>
                    <span>{extractedData.cleaned_text.length} chars</span>
                  </div>
                  <div className="text-viewer">
                    {extractedData.cleaned_text || "No cleaned text available."}
                  </div>
                </div>
              )}

              {/* Tab: Raw OCR */}
              {activeTab === "raw" && (
                <div className="text-view-container">
                  <div className="text-meta-strip">
                    <span>Direct text detections from PaddleOCR</span>
                    <span>{mappedBoxes.length} boxes</span>
                  </div>
                  <pre className="raw-terminal">
                    {extractedData.raw_text || "No raw text detected."}
                  </pre>
                </div>
              )}

              {/* Tab: JSON */}
              {activeTab === "json" && (
                <div className="text-view-container">
                  <div className="text-meta-strip">
                    <span>Full pipeline response payload</span>
                    <button
                      className="btn-sample"
                      onClick={() => handleCopy(JSON.stringify(extractedData, null, 2), "Full JSON")}
                    >
                      Copy JSON
                    </button>
                  </div>
                  <pre className="json-viewer">{JSON.stringify(extractedData, null, 2)}</pre>
                </div>
              )}
            </div>
          )}
        </section>
      </main>

      {toastMessage && <div className="toast-feedback">{toastMessage}</div>}

      <footer className="app-footer">
        CogniScan AI &bull; PaddleOCR + Qwen + Deterministic Legal Metrology Compliance
      </footer>
    </div>
  );
}

export default App;
