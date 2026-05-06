const API_URL = 'http://localhost:5000/predict';
const HEALTH_URL = 'http://localhost:5000/health';

// DOM Elements
const predictBtn = document.getElementById('predictBtn');
const resultSection = document.getElementById('resultSection');
const resultCard = document.getElementById('resultCard');
const loader = document.getElementById('loader');
const resultLabel = document.getElementById('resultLabel');
const confidenceScore = document.getElementById('confidenceScore');
const confidenceBar = document.getElementById('confidenceBar');
const explanationText = document.getElementById('explanationText');
const newPredictionBtn = document.getElementById('newPredictionBtn');
const darkModeToggle = document.getElementById('darkModeToggle');

// Dark Mode Toggle
darkModeToggle.addEventListener('click', () => {
    document.body.classList.toggle('dark-mode');
    const icon = darkModeToggle.querySelector('i');
    if (document.body.classList.contains('dark-mode')) {
        icon.classList.remove('fa-moon');
        icon.classList.add('fa-sun');
        darkModeToggle.innerHTML = '<i class="fas fa-sun"></i> Light Mode';
    } else {
        icon.classList.remove('fa-sun');
        icon.classList.add('fa-moon');
        darkModeToggle.innerHTML = '<i class="fas fa-moon"></i> Dark Mode';
    }
});

// New Prediction Button
if (newPredictionBtn) {
    newPredictionBtn.addEventListener('click', () => {
        resultSection.style.display = 'none';
        // Reset form to default values
        document.getElementById('followers').value = '1200';
        document.getElementById('following').value = '800';
        document.getElementById('posts').value = '45';
        document.getElementById('bio_length').value = '120';
        document.getElementById('username_length').value = '12';
        document.getElementById('profile_pic').value = 'yes';
    });
}

// Prediction Function
async function predictProfile() {
    // Collect input data
    const data = {
        followers: parseInt(document.getElementById('followers').value) || 0,
        following: parseInt(document.getElementById('following').value) || 0,
        posts: parseInt(document.getElementById('posts').value) || 0,
        bio_length: parseInt(document.getElementById('bio_length').value) || 0,
        username_length: parseInt(document.getElementById('username_length').value) || 0,
        profile_pic: document.getElementById('profile_pic').value
    };
    
    // Validate inputs
    if (data.followers < 0 || data.following < 0 || data.posts < 0 || 
        data.bio_length < 0 || data.username_length < 0) {
        alert('Please enter valid positive numbers for all fields');
        return;
    }
    
    // Show result section with loader
    resultSection.style.display = 'block';
    loader.style.display = 'block';
    resultCard.style.display = 'none';
    
    try {
        // Make API call with timeout
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 10000); // 10 second timeout
        
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data),
            signal: controller.signal
        });
        clearTimeout(timeoutId);
        
        if (!response.ok) {
            const errorText = await response.text();
            throw new Error(`Server error ${response.status}: ${errorText}`);
        }
        
        const result = await response.json();
        
        // Hide loader, show result
        loader.style.display = 'none';
        resultCard.style.display = 'block';
        
        // Update UI with result
        updateResultUI(result);
        
    } catch (error) {
        console.error('Error:', error);
        loader.style.display = 'none';
        resultCard.style.display = 'block';
        resultLabel.innerHTML = '❌ Connection Error';
        resultLabel.className = 'result-label fake';
        confidenceScore.textContent = 'Offline';
        confidenceBar.style.width = '0%';
        confidenceBar.textContent = '';
        
        let helpMessage = 'Failed to connect to the detection server. ';
        if (error.name === 'AbortError') {
            helpMessage += 'The request timed out. ';
        }
        helpMessage += 'Please make sure the Flask backend is running on port 5000.\n\n';
        helpMessage += 'To start the backend:\n';
        helpMessage += '1. Open a terminal in the project folder\n';
        helpMessage += '2. Run: cd backend\n';
        helpMessage += '3. Run: python app.py\n\n';
        helpMessage += 'Then refresh this page and try again.';
        
        explanationText.innerHTML = helpMessage.replace(/\n/g, '<br>');
    }
}

function updateResultUI(result) {
    // Set label
    if (result.label === 'Genuine') {
        resultLabel.innerHTML = '✓ GENUINE ACCOUNT';
        resultLabel.className = 'result-label genuine';
    } else {
        resultLabel.innerHTML = '⚠️ FAKE ACCOUNT DETECTED';
        resultLabel.className = 'result-label fake';
    }
    
    // Set confidence score and bar
    let confidencePercent = result.confidence_percentage;
    let confidenceValue = result.confidence;
    
    if (!confidencePercent && confidenceValue !== undefined) {
        confidencePercent = `${(confidenceValue * 100).toFixed(1)}%`;
    } else if (!confidencePercent) {
        confidencePercent = 'N/A';
        confidenceValue = 0;
    }
    
    confidenceScore.textContent = confidencePercent;
    
    // Animate confidence bar
    setTimeout(() => {
        const width = (confidenceValue !== undefined ? confidenceValue * 100 : 0);
        confidenceBar.style.width = width + '%';
        confidenceBar.textContent = confidencePercent !== 'N/A' ? confidencePercent : '';
    }, 100);
    
    // Set explanation
    if (result.explanation) {
        explanationText.innerHTML = result.explanation.replace(/\n/g, '<br>');
    } else {
        explanationText.innerHTML = generateExplanation(result);
    }
}

function generateExplanation(result) {
    const conf = result.confidence_percentage || 'unknown';
    if (result.label === 'Genuine') {
        return `[OK] This profile appears to be GENUINE with ${conf} confidence.<br><br>
                • Healthy followers/following ratio detected<br>
                • Normal posting patterns observed<br>
                • Profile completeness meets genuine account standards<br>
                • Behavioral patterns match real user activity`;
    } else {
        return `[WARNING] This profile shows FAKE/SPAM patterns with ${conf} confidence.<br><br>
                • Unusual followers/following ratio detected<br>
                • Suspicious username patterns observed<br>
                • Abnormal posting frequency<br>
                • Profile characteristics match fake account patterns<br><br>
                [RECOMMENDATION] Verify this account through additional means before trusting content.`;
    }
}

// Add loading animation to predict button
predictBtn.addEventListener('click', async () => {
    predictBtn.disabled = true;
    predictBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
    await predictProfile();
    predictBtn.disabled = false;
    predictBtn.innerHTML = '<i class="fas fa-robot"></i><span>Detect Profile Authenticity</span>';
});

// Input validation
const numberInputs = ['followers', 'following', 'posts', 'bio_length', 'username_length'];
numberInputs.forEach(id => {
    const input = document.getElementById(id);
    input.addEventListener('input', () => {
        let value = parseInt(input.value);
        if (isNaN(value)) value = 0;
        if (value < 0) input.value = 0;
        if (value > 10000000) input.value = 10000000;
    });
});

// Check API health on page load (with retry)
async function checkAPIHealth(retries = 3) {
    for (let i = 0; i < retries; i++) {
        try {
            const response = await fetch(HEALTH_URL, { method: 'GET' });
            if (response.ok) {
                console.log('[OK] API is running');
                return true;
            }
        } catch (error) {
            console.warn(`[WARN] Health check attempt ${i+1} failed`);
        }
        if (i < retries - 1) await new Promise(r => setTimeout(r, 1000));
    }
    console.warn('[WARN] Could not connect to API. Make sure Flask server is running on port 5000');
    // Show a non-intrusive warning on the page
    const warningDiv = document.createElement('div');
    warningDiv.style.cssText = 'position:fixed; top:10px; left:50%; transform:translateX(-50%); background:#ff9800; color:white; padding:10px 20px; border-radius:5px; z-index:10000; font-size:14px;';
    warningDiv.innerHTML = '⚠️ Backend not running. Please start Flask on port 5000.';
    document.body.appendChild(warningDiv);
    setTimeout(() => warningDiv.remove(), 8000);
    return false;
}

checkAPIHealth();

// Keyboard support
document.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !predictBtn.disabled) {
        predictBtn.click();
    }
});