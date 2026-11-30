// Global state
let currentTab = 'dashboard';
let configs = [];
let evaluations = [];

// Initialize app
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
    setupEventListeners();
    checkServerStatus();
    loadConfigs();
    loadHistory();
});

function initializeApp() {
    // Show dashboard by default
    showTab('dashboard');
    
    // Load initial data
    updateDashboard();
}

function setupEventListeners() {
    // Tab navigation
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const tabName = e.target.dataset.tab;
            showTab(tabName);
        });
    });
    
    // Configuration form
    const configForm = document.getElementById('configForm');
    if (configForm) {
        configForm.addEventListener('submit', handleConfigSubmit);
    }
    
    // Evaluation form
    const evaluationForm = document.getElementById('evaluationForm');
    if (evaluationForm) {
        evaluationForm.addEventListener('submit', handleEvaluationSubmit);
    }
}

function showTab(tabName) {
    // Update tab buttons
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
        if (btn.dataset.tab === tabName) {
            btn.classList.add('active');
        }
    });
    
    // Update tab content
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    
    const targetTab = document.getElementById(tabName);
    if (targetTab) {
        targetTab.classList.add('active');
        currentTab = tabName;
        
        // Load data when switching tabs
        if (tabName === 'evaluate') {
            populateConfigSelect();
        }
    }
}

async function checkServerStatus() {
    try {
        const response = await fetch('/api/status');
        const data = await response.json();
        
        const statusIndicator = document.getElementById('statusIndicator');
        const statusText = document.getElementById('statusText');
        
        if (data.groq_connected) {
            statusText.textContent = `Connected (${data.model_name})`;
            statusIndicator.querySelector('.status-dot').style.background = '#48bb78';
        } else {
            statusText.textContent = 'API Disconnected';
            statusIndicator.querySelector('.status-dot').style.background = '#f56565';
        }
        
        // Update dashboard stats
        document.getElementById('configCount').textContent = data.saved_configs;
        document.getElementById('evalCount').textContent = data.evaluations;
        
    } catch (error) {
        console.error('Status check failed:', error);
        showToast('Failed to check server status', 'error');
    }
}

async function handleConfigSubmit(e) {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    
    try {
        showLoading(true);
        
        const response = await fetch('/api/save-config', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            showToast('Configuration saved successfully!', 'success');
            resetForm();
            loadConfigs();
            checkServerStatus();
        } else {
            showToast(`Error: ${result.error}`, 'error');
        }
        
    } catch (error) {
        console.error('Config save failed:', error);
        showToast('Failed to save configuration', 'error');
    } finally {
        showLoading(false);
    }
}

async function handleEvaluationSubmit(e) {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    
    try {
        showLoading(true);
        showEvaluationProgress(true);
        
        const response = await fetch('/api/evaluate', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            showToast('Evaluation completed successfully!', 'success');
            displayEvaluationResults(result.result);
            loadHistory();
            checkServerStatus();
        } else {
            showToast(`Error: ${result.error}`, 'error');
        }
        
    } catch (error) {
        console.error('Evaluation failed:', error);
        showToast('Failed to run evaluation', 'error');
    } finally {
        showLoading(false);
        showEvaluationProgress(false);
    }
}

async function loadConfigs() {
    try {
        const response = await fetch('/api/configs');
        configs = await response.json();
        
        displayConfigs();
        populateConfigSelect();
        
    } catch (error) {
        console.error('Failed to load configs:', error);
        showToast('Failed to load configurations', 'error');
    }
}

async function loadHistory() {
    try {
        const response = await fetch('/api/history');
        evaluations = await response.json();
        
        displayHistory();
        displayRecentEvaluations();
        
    } catch (error) {
        console.error('Failed to load history:', error);
        showToast('Failed to load evaluation history', 'error');
    }
}

function displayConfigs() {
    const container = document.getElementById('savedConfigs');
    
    if (configs.length === 0) {
        container.innerHTML = `
            <div class="no-data">
                <i class="fas fa-cog"></i>
                <p>No configurations yet. Add your first chatbot configuration above!</p>
            </div>
        `;
        return;
    }
    
    container.innerHTML = configs.map(config => `
        <div class="config-item">
            <div class="config-header">
                <div class="config-name">${config.name}</div>
                <div class="config-actions">
                    <button class="btn btn-small btn-secondary" onclick="editConfig('${config.id}')">
                        <i class="fas fa-edit"></i> Edit
                    </button>
                    <button class="btn btn-small btn-secondary" onclick="deleteConfig('${config.id}')">
                        <i class="fas fa-trash"></i> Delete
                    </button>
                </div>
            </div>
            <div class="config-details">
                <p><strong>URL:</strong> ${config.api_url}</p>
                <p><strong>Method:</strong> ${config.method}</p>
                <p><strong>Created:</strong> ${new Date(config.created_at).toLocaleString()}</p>
            </div>
        </div>
    `).join('');
}

function displayHistory() {
    const container = document.getElementById('historyList');
    
    if (evaluations.length === 0) {
        container.innerHTML = `
            <div class="no-data">
                <i class="fas fa-history"></i>
                <p>No evaluation history yet. Run some evaluations to see results here!</p>
            </div>
        `;
        return;
    }
    
    container.innerHTML = evaluations.reverse().map(evaluation => `
        <div class="history-item">
            <div class="history-header">
                <div class="history-title">
                    ${evaluation.config.name} - ${evaluation.domain} (${evaluation.persona})
                </div>
                <div class="history-actions">
                    <button class="btn btn-small btn-secondary" onclick="viewEvaluation('${evaluation.id}')">
                        <i class="fas fa-eye"></i> View Details
                    </button>
                </div>
            </div>
            <div class="evaluation-summary">
                <div class="results-grid">
                    <div class="result-card">
                        <div class="result-value">${evaluation.metrics.success_rate}%</div>
                        <div class="result-label">Success Rate</div>
                    </div>
                    <div class="result-card">
                        <div class="result-value">${evaluation.metrics.quality_score}/10</div>
                        <div class="result-label">Quality Score</div>
                    </div>
                    <div class="result-card">
                        <div class="result-value">${evaluation.metrics.avg_time}s</div>
                        <div class="result-label">Avg Response Time</div>
                    </div>
                    <div class="result-card">
                        <div class="result-value">${evaluation.conversations.length}</div>
                        <div class="result-label">Conversations</div>
                    </div>
                </div>
                <p><small>Evaluated on ${new Date(evaluation.timestamp).toLocaleString()}</small></p>
            </div>
        </div>
    `).join('');
}

function displayRecentEvaluations() {
    const container = document.getElementById('recentEvaluations');
    const recentEvals = evaluations.slice(-5);
    
    if (recentEvals.length === 0) {
        container.innerHTML = `
            <div class="no-data">
                <i class="fas fa-inbox"></i>
                <p>No evaluations yet. Configure a chatbot and run your first evaluation!</p>
            </div>
        `;
        return;
    }
    
    container.innerHTML = recentEvals.map(evaluation => `
        <div class="evaluation-item">
            <div class="evaluation-header">
                <div class="evaluation-title">
                    ${evaluation.config.name} - ${evaluation.domain}
                </div>
                <div class="evaluation-score">
                    Quality: ${evaluation.metrics.quality_score}/10
                </div>
            </div>
            <p><small>${new Date(evaluation.timestamp).toLocaleString()}</small></p>
        </div>
    `).join('');
}

function populateConfigSelect() {
    const select = document.getElementById('configSelect');
    if (!select) return;
    
    select.innerHTML = '<option value="">Choose a chatbot configuration...</option>' +
        configs.map(config => `<option value="${config.id}">${config.name}</option>`).join('');
}

function displayEvaluationResults(evaluation) {
    const resultsContainer = document.getElementById('evaluationResults');
    const resultsGrid = document.getElementById('resultsGrid');
    const conversationsDetail = document.getElementById('conversationsDetail');
    
    // Display metrics
    resultsGrid.innerHTML = `
        <div class="result-card">
            <div class="result-value">${evaluation.metrics.success_rate}%</div>
            <div class="result-label">Success Rate</div>
        </div>
        <div class="result-card">
            <div class="result-value">${evaluation.metrics.failure_rate}%</div>
            <div class="result-label">Failure Rate</div>
        </div>
        <div class="result-card">
            <div class="result-value">${evaluation.metrics.quality_score}/10</div>
            <div class="result-label">Quality Score</div>
        </div>
        <div class="result-card">
            <div class="result-value">${evaluation.metrics.avg_time}s</div>
            <div class="result-label">Avg Response Time</div>
        </div>
        <div class="result-card">
            <div class="result-value">${evaluation.metrics.total_messages}</div>
            <div class="result-label">Total Messages</div>
        </div>
    `;
    
    // Display conversation details
    conversationsDetail.innerHTML = `
        <h4><i class="fas fa-comments"></i> Conversation Details</h4>
        ${evaluation.conversations.map((conv, index) => `
            <div class="conversation-detail" style="margin-bottom: 1rem; padding: 1rem; background: white; border-radius: 8px;">
                <h5>Conversation ${index + 1} ${conv.success ? '✅' : '❌'}</h5>
                <p><strong>Duration:</strong> ${conv.duration.toFixed(2)}s</p>
                <div class="messages" style="margin-top: 0.5rem;">
                    ${conv.messages.map(msg => `
                        <div class="message" style="margin: 0.5rem 0; padding: 0.5rem; background: ${msg.speaker === 'user' ? '#e3f2fd' : '#f3e5f5'}; border-radius: 4px;">
                            <strong>${msg.speaker === 'user' ? 'User' : 'Bot'}:</strong> ${msg.message}
                        </div>
                    `).join('')}
                </div>
            </div>
        `).join('')}
    `;
    
    resultsContainer.style.display = 'block';
}

function showEvaluationProgress(show) {
    const progressContainer = document.getElementById('evaluationProgress');
    if (progressContainer) {
        progressContainer.style.display = show ? 'block' : 'none';
    }
}

function showLoading(show) {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) {
        overlay.style.display = show ? 'flex' : 'none';
    }
}

function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    
    const icon = type === 'success' ? 'check-circle' : type === 'error' ? 'exclamation-circle' : 'info-circle';
    
    toast.innerHTML = `
        <i class="fas fa-${icon}"></i>
        <span>${message}</span>
    `;
    
    container.appendChild(toast);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        toast.remove();
    }, 5000);
}

function resetForm() {
    const form = document.getElementById('configForm');
    if (form) {
        form.reset();
    }
}

function updateDashboard() {
    checkServerStatus();
    loadConfigs();
    loadHistory();
}

// Utility functions for config management
function editConfig(configId) {
    const config = configs.find(c => c.id === configId);
    if (config) {
        // Populate form with config data
        document.getElementById('chatbotName').value = config.name;
        document.getElementById('apiUrl').value = config.api_url;
        document.getElementById('method').value = config.method;
        document.getElementById('headers').value = JSON.stringify(config.headers, null, 2);
        document.getElementById('payloadTemplate').value = JSON.stringify(config.payload_template, null, 2);
        document.getElementById('responsePath').value = config.response_path || '';
        document.getElementById('timeout').value = config.timeout;
        
        // Switch to configure tab
        showTab('configure');
        showToast('Configuration loaded for editing', 'info');
    }
}

function deleteConfig(configId) {
    if (confirm('Are you sure you want to delete this configuration?')) {
        // Note: This is a client-side delete. In a real app, you'd call a delete API
        configs = configs.filter(c => c.id !== configId);
        displayConfigs();
        showToast('Configuration deleted', 'success');
    }
}

function viewEvaluation(evaluationId) {
    const evaluation = evaluations.find(e => e.id === evaluationId);
    if (evaluation) {
        displayEvaluationResults(evaluation);
        showTab('evaluate');
        showToast('Evaluation details loaded', 'info');
    }
}

// Auto-refresh status every 30 seconds
setInterval(checkServerStatus, 30000);

