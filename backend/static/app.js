async function fetchModels() {
  const res = await fetch('/api/models');
  if (!res.ok) throw new Error('Failed to load models');
  return await res.json();
}

function el(tag, attrs = {}, text = '') {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text) e.textContent = text;
  return e;
}

function scrollToBottom() {
  const chat = document.getElementById('chat');
  try {
    chat.scrollTo({ top: chat.scrollHeight, behavior: 'smooth' });
  } catch {
    chat.scrollTop = chat.scrollHeight;
  }
}

function addMessage(role, text, metaText) {
  const chat = document.getElementById('chat');

  const row = el('div', { class: `msg ${role} fade-in` });
  const bubble = el('div', { class: `bubble ${role}` });
  bubble.textContent = text;
  row.appendChild(bubble);

  if (metaText) {
    const meta = el('div', { class: 'meta' });
    meta.textContent = metaText;
    bubble.appendChild(meta);
  }

  chat.appendChild(row);
  scrollToBottom();
}

function setNote(text) {
  const note = document.getElementById('note');
  note.textContent = text || '';
}

function showTyping() {
  const chat = document.getElementById('chat');
  const existing = document.getElementById('typing');
  if (existing) return;

  const row = el('div', { class: 'msg bot fade-in', id: 'typing' });
  const bubble = el('div', { class: 'bubble bot' });

  const typing = el('div', { class: 'typing' });
  typing.appendChild(el('span', { class: 'dot' }));
  typing.appendChild(el('span', { class: 'dot' }));
  typing.appendChild(el('span', { class: 'dot' }));

  const label = el('span', { class: '' }, 'Thinking');
  label.style.opacity = '0.85';
  label.style.fontSize = '12px';
  label.style.marginLeft = '8px';

  bubble.appendChild(typing);
  bubble.appendChild(label);
  row.appendChild(bubble);
  chat.appendChild(row);
  scrollToBottom();
}

function hideTyping() {
  const existing = document.getElementById('typing');
  if (existing) existing.remove();
}

async function sendMessage() {
  const input = document.getElementById('message');
  const sendBtn = document.getElementById('send');

  const msg = (input.value || '').trim();
  if (!msg) return;

  // Use default models (no user selection needed)
  const intentModel = 'bart_mnli';
  const entityModel = 'kb_matcher';

  addMessage('user', msg);
  input.value = '';
  sendBtn.disabled = true;
  setNote('Processing your query with AI...');
  showTyping();

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: msg, intent_model: intentModel, entity_model: entityModel })
    });

    const data = await res.json();
    if (!res.ok) {
      hideTyping();
      addMessage('bot', data.error || 'Request failed');
      return;
    }

    hideTyping();

    // Build meta info - hide specific model names, show AI Assistant
    const sourceLabel = data.response_source === 'ai_generated' ? '🤖 AI Assistant' : '📚 Knowledge Base';
    const meta = `${sourceLabel} • Intent: ${data.intent.name}`;

    const lines = [data.response];
    const ents = [];
    if (data.entities.diseases?.length) ents.push('Diseases: ' + data.entities.diseases.join(', '));
    if (data.entities.symptoms?.length) ents.push('Symptoms: ' + data.entities.symptoms.join(', '));
    if (data.entities.medicines?.length) ents.push('Medicines: ' + data.entities.medicines.join(', '));
    if (ents.length) lines.push('', ents.join('\n'));
    lines.push('', data.disclaimer);

    addMessage('bot', lines.join('\n').trim(), meta);
  } catch (e) {
    hideTyping();
    addMessage('bot', String(e.message || e));
  } finally {
    sendBtn.disabled = false;
    setNote('');
  }
}

async function init() {
  // No need to load models for dropdowns anymore

  document.getElementById('send').addEventListener('click', sendMessage);
  document.getElementById('message').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') sendMessage();
  });

  const clearBtn = document.getElementById('clear');
  if (clearBtn) {
    clearBtn.addEventListener('click', () => {
      hideTyping();
      document.getElementById('chat').innerHTML = '';
      addMessage('bot', 'Hello! I\'m your AI Medical Assistant. Ask about symptoms, diseases, medicines, or general wellness.');
    });
  }

  const chips = document.getElementById('chips');
  if (chips) {
    chips.addEventListener('click', (e) => {
      const btn = e.target && e.target.closest ? e.target.closest('button[data-prompt]') : null;
      if (!btn) return;
      const prompt = btn.getAttribute('data-prompt') || '';
      const input = document.getElementById('message');
      input.value = prompt;
      input.focus();
      sendMessage();
    });
  }

  addMessage('bot', 'Hello! I\'m your AI Medical Assistant. Ask about symptoms, diseases, medicines, or general wellness. I\'ll provide comprehensive guidance including medications, precautions, and home remedies.');
}

init().catch((e) => {
  document.getElementById('note').textContent = String(e.message || e);
});
