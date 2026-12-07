const elements = {
  apiStatus: document.getElementById("apiStatus"),
  apiStatusText: document.getElementById("apiStatusText"),
  chunkCount: document.getElementById("chunkCount"),
  indexStatus: document.getElementById("indexStatus"),
  activeModel: document.getElementById("activeModel"),
  activeProvider: document.getElementById("activeProvider"),
  providerSelect: document.getElementById("providerSelect"),
  modelSelect: document.getElementById("modelSelect"),
  providerAvailability: document.getElementById("providerAvailability"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  selectedFile: document.getElementById("selectedFile"),
  selectedFileName: document.getElementById("selectedFileName"),
  selectedFileSize: document.getElementById("selectedFileSize"),
  removeFile: document.getElementById("removeFile"),
  uploadButton: document.getElementById("uploadButton"),
  uploadMessage: document.getElementById("uploadMessage"),
  questionForm: document.getElementById("questionForm"),
  questionInput: document.getElementById("questionInput"),
  sendButton: document.getElementById("sendButton"),
  chatTranscript: document.getElementById("chatTranscript"),
  suggestions: document.getElementById("suggestions"),
};

const markdownRenderer = window.markdownit({
  html: false,
  linkify: true,
  typographer: true,
});

let selectedFile = null;
let isUploading = false;
let isAsking = false;
let availableProviders = [];

async function requestJson(url, options) {
  const response = await fetch(url, options);
  let payload = {};

  try {
    payload = await response.json();
  } catch {
    payload = {};
  }

  if (!response.ok) {
    throw new Error(payload.detail || `Request failed (${response.status}).`);
  }

  return payload;
}

function setApiStatus(isOnline) {
  elements.apiStatus.classList.toggle("is-online", isOnline);
  elements.apiStatus.classList.toggle("is-offline", !isOnline);
  elements.apiStatusText.textContent = isOnline ? "API connected" : "API unavailable";
  elements.indexStatus.textContent = isOnline ? "Available" : "Offline";
}

function updateProviderSummary() {
  const provider = availableProviders.find(
    (item) => item.provider_id === elements.providerSelect.value
  );
  const model = elements.modelSelect.value;
  elements.activeModel.textContent = model || "Not configured";
  elements.activeProvider.textContent = provider?.display_name || "Choose a provider";
}

function updateModelOptions(providerId) {
  const provider = availableProviders.find((item) => item.provider_id === providerId);
  elements.modelSelect.replaceChildren();

  for (const model of provider?.models || []) {
    const option = document.createElement("option");
    option.value = model;
    option.textContent = model;
    elements.modelSelect.append(option);
  }

  if (!provider?.models?.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No model configured";
    elements.modelSelect.append(option);
  }

  const isAvailable = Boolean(provider?.configured && provider.models?.length);
  elements.providerSelect.disabled = isAsking || !availableProviders.some(
    (item) => item.configured && item.models?.length
  );
  elements.modelSelect.disabled = isAsking || !isAvailable;
  elements.providerAvailability.textContent = isAvailable
    ? "Your question and matching document excerpts are sent to this provider."
    : "Configure an API key and model in .env to enable this provider.";
  updateProviderSummary();
  updateSendButtonState();
}

async function refreshProviders() {
  try {
    const data = await requestJson("/providers");
    availableProviders = Array.isArray(data.providers) ? data.providers : [];
    elements.providerSelect.replaceChildren();

    for (const provider of availableProviders) {
      const option = document.createElement("option");
      option.value = provider.provider_id;
      option.textContent = provider.configured
        ? provider.display_name
        : `${provider.display_name} (not configured)`;
      option.disabled = !provider.configured || !provider.models?.length;
      elements.providerSelect.append(option);
    }

    const firstAvailable = availableProviders.find(
      (provider) => provider.configured && provider.models?.length
    );
    if (firstAvailable) {
      elements.providerSelect.value = firstAvailable.provider_id;
      updateModelOptions(firstAvailable.provider_id);
    } else {
      elements.providerAvailability.textContent =
        "No AI provider is configured. Add credentials and a model in .env.";
      elements.providerSelect.disabled = true;
      updateModelOptions("");
    }
  } catch (error) {
    elements.providerAvailability.textContent = `Could not load providers: ${error.message}`;
    elements.providerSelect.disabled = true;
    elements.modelSelect.disabled = true;
    updateSendButtonState();
  }
}

async function refreshStats() {
  try {
    const data = await requestJson("/stats");
    elements.chunkCount.textContent = Number(data.stored_chunks || 0).toLocaleString();
    elements.indexStatus.textContent = "Available";
    setApiStatus(true);
  } catch (error) {
    setApiStatus(false);
    elements.uploadMessage.textContent = error.message;
    elements.uploadMessage.className = "upload-message is-error";
  }
}

function formatFileSize(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function showUploadMessage(message, type = "") {
  elements.uploadMessage.textContent = message;
  elements.uploadMessage.className = `upload-message${type ? ` is-${type}` : ""}`;
}

function selectFile(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    selectedFile = null;
    elements.fileInput.value = "";
    updateSelectedFile();
    showUploadMessage("Please choose a PDF file.", "error");
    return;
  }

  selectedFile = file;
  showUploadMessage("");
  updateSelectedFile();
}

function updateSelectedFile() {
  const hasFile = Boolean(selectedFile);
  elements.selectedFile.hidden = !hasFile;
  elements.dropzone.hidden = hasFile;
  elements.uploadButton.disabled = !hasFile || isUploading;

  if (hasFile) {
    elements.selectedFileName.textContent = selectedFile.name;
    elements.selectedFileSize.textContent = formatFileSize(selectedFile.size);
  }
}

function setUploading(isLoading) {
  isUploading = isLoading;
  elements.uploadButton.disabled = isLoading || !selectedFile;
  elements.uploadButton.classList.toggle("is-loading", isLoading);
  elements.uploadButton.querySelector(".button-label").textContent =
    isLoading ? "Uploading and indexing..." : "Upload and index PDF";
  elements.dropzone.setAttribute("aria-disabled", String(isLoading));
}

async function uploadSelectedFile() {
  if (!selectedFile || isUploading) return;

  const formData = new FormData();
  formData.append("file", selectedFile);
  setUploading(true);
  showUploadMessage("Extracting text, creating embeddings, and indexing your PDF...");

  try {
    const result = await requestJson("/upload", { method: "POST", body: formData });
    showUploadMessage(
      `${result.filename} indexed successfully · ${result.pages_read} pages · ${result.chunks_stored} chunks.`,
      "success"
    );
    selectedFile = null;
    elements.fileInput.value = "";
    updateSelectedFile();
    await refreshStats();
  } catch (error) {
    showUploadMessage(error.message, "error");
  } finally {
    setUploading(false);
    updateSelectedFile();
  }
}

function appendMessage(role, text, sources = [], details = null) {
  const message = document.createElement("div");
  message.className = `chat-message ${role}`;

  const avatar = document.createElement("span");
  avatar.className = "message-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = role === "user" ? "You" : "AI";

  const body = document.createElement("div");
  body.className = "message-body";

  const name = document.createElement("span");
  name.className = "message-name";
  name.textContent = role === "user"
    ? "You"
    : details?.provider
      ? `Document assistant · ${details.provider}/${details.model}`
      : "Document assistant";

  const content = document.createElement(role === "assistant" ? "div" : "p");
  content.className = "message-text";
  if (role === "assistant") {
    const renderedMarkdown = markdownRenderer.render(text);
    content.innerHTML = DOMPurify.sanitize(renderedMarkdown);
  } else {
    content.textContent = text;
  }
  body.append(name, content);

  if (role === "assistant" && details?.response_time_ms !== undefined) {
    const metadata = document.createElement("span");
    metadata.className = "message-meta";
    metadata.textContent = `Completed in ${Math.round(details.response_time_ms)} ms`;
    body.append(metadata);
  }

  if (sources.length) {
    const sourceList = document.createElement("div");
    sourceList.className = "source-list";
    sourceList.setAttribute("aria-label", "Answer sources");

    for (const source of sources) {
      const chip = document.createElement("span");
      chip.className = "source-chip";
      chip.textContent = `${source.filename} · page ${source.page}`;
      sourceList.append(chip);
    }

    body.append(sourceList);
  }

  message.append(avatar, body);
  elements.chatTranscript.append(message);
  elements.chatTranscript.scrollTop = elements.chatTranscript.scrollHeight;
}

function appendTypingIndicator() {
  const message = document.createElement("div");
  message.className = "chat-message assistant";
  message.id = "typingIndicator";

  const avatar = document.createElement("span");
  avatar.className = "message-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = "AI";

  const body = document.createElement("div");
  body.className = "message-body";
  const name = document.createElement("span");
  name.className = "message-name";
  name.textContent = "Searching your documents";
  const dots = document.createElement("span");
  dots.className = "message-text typing-dots";
  dots.setAttribute("aria-label", "Thinking");
  dots.innerHTML = "<span></span><span></span><span></span>";
  body.append(name, dots);
  message.append(avatar, body);
  elements.chatTranscript.append(message);
  elements.chatTranscript.scrollTop = elements.chatTranscript.scrollHeight;
}

function setAsking(isLoading) {
  isAsking = isLoading;
  elements.providerSelect.disabled = isLoading || !availableProviders.some(
    (item) => item.configured && item.models?.length
  );
  elements.modelSelect.disabled = isLoading || !elements.modelSelect.value;
  updateSendButtonState();
  elements.questionInput.disabled = isLoading;
}

function updateSendButtonState() {
  elements.sendButton.disabled =
    isAsking ||
    elements.questionInput.value.trim().length < 2 ||
    !elements.providerSelect.value ||
    !elements.modelSelect.value;
}

async function askQuestion(question) {
  const normalizedQuestion = question.trim();
  if (normalizedQuestion.length < 2 || isAsking) return;
  if (!elements.providerSelect.value || !elements.modelSelect.value) {
    elements.providerAvailability.textContent =
      "Configure an AI provider and model before asking a question.";
    return;
  }

  appendMessage("user", normalizedQuestion);
  elements.questionInput.value = "";
  elements.questionInput.style.height = "auto";
  elements.suggestions.hidden = true;
  setAsking(true);
  appendTypingIndicator();

  try {
    const result = await requestJson("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: normalizedQuestion,
        top_k: 4,
        provider: elements.providerSelect.value,
        model: elements.modelSelect.value,
      }),
    });
    document.getElementById("typingIndicator")?.remove();
    appendMessage("assistant", result.answer, result.sources || [], result);
  } catch (error) {
    document.getElementById("typingIndicator")?.remove();
    appendMessage("assistant", `I couldn’t complete that request: ${error.message}`);
  } finally {
    setAsking(false);
    elements.questionInput.focus();
  }
}

elements.dropzone.addEventListener("click", () => {
  if (!isUploading) elements.fileInput.click();
});

elements.dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    if (!isUploading) elements.fileInput.click();
  }
});

elements.fileInput.addEventListener("change", (event) => {
  selectFile(event.target.files[0]);
});

elements.removeFile.addEventListener("click", () => {
  selectedFile = null;
  elements.fileInput.value = "";
  showUploadMessage("");
  updateSelectedFile();
});

elements.uploadButton.addEventListener("click", uploadSelectedFile);

for (const eventName of ["dragenter", "dragover"]) {
  elements.dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropzone.classList.add("is-dragging");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  elements.dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropzone.classList.remove("is-dragging");
  });
}

elements.dropzone.addEventListener("drop", (event) => {
  selectFile(event.dataTransfer.files[0]);
});

elements.questionInput.addEventListener("input", () => {
  elements.questionInput.style.height = "auto";
  elements.questionInput.style.height = `${Math.min(elements.questionInput.scrollHeight, 110)}px`;
  updateSendButtonState();
});

elements.providerSelect.addEventListener("change", (event) => {
  updateModelOptions(event.target.value);
});

elements.modelSelect.addEventListener("change", updateProviderSummary);

elements.questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    elements.questionForm.requestSubmit();
  }
});

elements.questionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  askQuestion(elements.questionInput.value);
});

elements.suggestions.addEventListener("click", (event) => {
  const button = event.target.closest("[data-question]");
  if (button) askQuestion(button.dataset.question);
});

refreshStats();
refreshProviders();
