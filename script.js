const API_BASE = "http://localhost:7860";

// DOM Elements
const resetBtn = document.getElementById('reset-btn');
const monitorBtn = document.getElementById('monitor-btn');
const taskLevelSelect = document.getElementById('task-level');

const statStep = document.getElementById('stat-step');
const statSurvival = document.getElementById('stat-survival');
const statRecovery = document.getElementById('stat-recovery');
const statScore = document.getElementById('stat-score');

const countIcu = document.getElementById('count-icu');
const countVent = document.getElementById('count-vent');
const countDoc = document.getElementById('count-doc');
const barIcu = document.getElementById('icu-bar');
const barVent = document.getElementById('vent-bar');
const barDoc = document.getElementById('doc-bar');

const patientsGrid = document.getElementById('patients-grid');
const activeCount = document.getElementById('active-patients-count');
const logsContainer = document.getElementById('logs-container');

// Initialization
async function init() {
    setupEventListeners();
    await resetEnvironment(); // Bootstrap the env on load
}

function setupEventListeners() {
    resetBtn.addEventListener('click', resetEnvironment);
    monitorBtn.addEventListener('click', () => sendAction('monitor'));
}

function logMessage(msg, isReset=false) {
    if (isReset) {
        logsContainer.innerHTML = '';
    }
    if (msg) {
        const div = document.createElement('div');
        div.className = 'log-entry';
        div.textContent = msg;
        logsContainer.prepend(div);
    }
}

async function resetEnvironment() {
    const level = taskLevelSelect.value;
    try {
        const res = await fetch(`${API_BASE}/reset?task_level=${level}`, { method: 'POST' });
        const obs = await res.json();
        logMessage(`Environment reset. Task Level: ${level}`, true);
        
        const stateRes = await fetch(`${API_BASE}/state`);
        const state = await stateRes.json();
        
        render(obs, state);
    } catch (e) {
        logMessage(`Error connecting to server: ${e.message}`);
    }
}

async function sendAction(action_type, patient_id = null) {
    try {
        const payload = { action_type };
        if (patient_id !== null) payload.patient_id = patient_id;
        
        const res = await fetch(`${API_BASE}/step`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const obs = await res.json();
        
        if (obs.message) {
            logMessage(`Step ${obs.time_step}: ${obs.message}`);
        }
        
        const stateRes = await fetch(`${API_BASE}/state`);
        const state = await stateRes.json();
        
        render(obs, state);
        
        if (obs.done) {
            logMessage(`--- Simulation Complete ---`);
            disableAllInputs();
        }
    } catch (e) {
        logMessage(`Action Error: ${e.message}`);
    }
}

function disableAllInputs() {
    monitorBtn.disabled = true;
    document.querySelectorAll('.action-btn').forEach(b => b.disabled = true);
}

function render(obs, state) {
    // 1. Update Global Stats
    statStep.textContent = state.step_count;
    statSurvival.textContent = `${(state.survival_rate * 100).toFixed(1)}%`;
    statRecovery.textContent = `${(state.avg_recovery_progress * 100).toFixed(1)}%`;
    statScore.textContent = state.total_reward.toFixed(2);

    // 2. Update Resources
    const res = obs.resources;
    countIcu.textContent = `${res.available_icu_beds}/${res.total_icu_beds}`;
    barIcu.style.width = `${(res.available_icu_beds / Math.max(res.total_icu_beds, 1)) * 100}%`;
    barIcu.style.backgroundColor = res.available_icu_beds === 0 ? 'var(--critical)' : 'var(--accent)';

    countVent.textContent = `${res.available_ventilators}/${res.total_ventilators}`;
    barVent.style.width = `${(res.available_ventilators / Math.max(res.total_ventilators, 1)) * 100}%`;
    barVent.style.backgroundColor = res.available_ventilators === 0 ? 'var(--critical)' : 'var(--accent)';

    countDoc.textContent = `${res.available_doctors}/${res.total_doctors}`;
    barDoc.style.width = `${(res.available_doctors / Math.max(res.total_doctors, 1)) * 100}%`;
    barDoc.style.backgroundColor = res.available_doctors === 0 ? 'var(--critical)' : 'var(--accent)';

    // 3. Update Patients Grid
    patientsGrid.innerHTML = '';
    activeCount.textContent = obs.patients.length;
    
    // Sort patients (critical first, then by severity)
    const sorted = obs.patients.sort((a,b) => {
        if(a.stability === 'CRITICAL' && b.stability !== 'CRITICAL') return -1;
        if(b.stability === 'CRITICAL' && a.stability !== 'CRITICAL') return 1;
        return b.severity - a.severity;
    });

    sorted.forEach(p => {
        const card = document.createElement('div');
        const statusClass = `status-${p.stability.toLowerCase()}`;
        card.className = `patient-card ${statusClass}`;
        
        let resourceText = p.assigned_resource.toLowerCase();
        if (resourceText === 'icu_bed') resourceText = 'ICU';
        else if (resourceText === 'ventilator') resourceText = 'VENT';
        else resourceText = 'NONE';
        
        card.innerHTML = `
            <div class="card-header">
                <span class="patient-id">Patient #${p.id}</span>
                <span class="stability-badge">${p.stability}</span>
            </div>
            
            <div class="card-metrics">
                <div class="metric">
                    <span>Severity</span>
                    <strong>${p.severity.toFixed(1)}</strong>
                </div>
                <div class="metric">
                    <span>Wait Time</span>
                    <strong>${p.wait_time} t</strong>
                </div>
                <div class="metric">
                    <span>Adherence</span>
                    <strong>${(p.adherence * 100).toFixed(0)}%</strong>
                </div>
                <div class="metric">
                    <span>Recovery</span>
                    <strong>${(p.recovery_progress * 100).toFixed(0)}%</strong>
                </div>
            </div>

            <div class="treatment-status">
                <div class="dot ${p.is_being_treated ? 'active' : ''}"></div>
                <span>${p.is_being_treated ? 'Being Treated' : 'Waiting for Doctor'}</span>
                | <span style="font-weight: 600; color: var(--accent);">${resourceText}</span>
            </div>

            <div class="card-actions">
                <button class="action-btn treat-btn" onclick="sendAction('treat', ${p.id})" ${p.is_being_treated ? 'disabled' : ''}>🩺 Treat</button>
                <button class="action-btn" onclick="sendAction('prioritize', ${p.id})">⚠️ Triage</button>
                <button class="action-btn" onclick="sendAction('assign_icu', ${p.id})" ${p.assigned_resource === 'icu_bed' ? 'disabled' : ''}>🛏️ ICU</button>
                <button class="action-btn" onclick="sendAction('assign_ventilator', ${p.id})" ${p.assigned_resource === 'ventilator' ? 'disabled' : ''}>🫁 Vent</button>
                <button class="action-btn" onclick="sendAction('adjust_adherence', ${p.id})" ${p.adherence > 0.95 ? 'disabled' : ''}>💊 Adherence</button>
            </div>
        `;
        patientsGrid.appendChild(card);
    });
    
    // Enable/disable monitor if done
    monitorBtn.disabled = obs.done;
}

// Start
init();
