const API_URL = 'http://localhost:5000/predict';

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
        // Make API call
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data)
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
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
        resultLabel.innerHTML = '❌ Error';
        resultLabel.className = 'result-label fake';
        confidenceScore.textContent = 'Connection Error';
        explanationText.innerHTML = 'Failed to connect to the detection server. Please make sure the Flask backend is running on port 5000.';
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
    
    // Set confidence score
    const confidencePercent = result.confidence_percentage || `${(result.confidence * 100).toFixed(1)}%`;
    confidenceScore.textContent = confidencePercent;
    
    // Animate confidence bar
    setTimeout(() => {
        confidenceBar.style.width = result.confidence * 100 + '%';
        confidenceBar.textContent = confidencePercent;
    }, 100);
    
    // Set explanation
    if (result.explanation) {
        explanationText.innerHTML = result.explanation.replace(/\n/g, '<br>');
    } else {
        // Generate default explanation
        explanationText.innerHTML = generateExplanation(result);
    }
}

function generateExplanation(result) {
    if (result.label === 'Genuine') {
        return `✅ This profile appears to be GENUINE with ${result.confidence_percentage} confidence.<br><br>
                • Healthy followers/following ratio detected<br>
                • Normal posting patterns observed<br>
                • Profile completeness meets genuine account standards<br>
                • Behavioral patterns match real user activity`;
    } else {
        return `⚠️ This profile shows FAKE/SPAM patterns with ${result.confidence_percentage} confidence.<br><br>
                • Unusual followers/following ratio detected<br>
                • Suspicious username patterns observed<br>
                • Abnormal posting frequency<br>
                • Profile characteristics match fake account patterns<br><br>
                🔍 Recommendation: Verify this account through additional means before trusting content.`;
    }
}

// Add loading animation to predict button
predictBtn.addEventListener('click', async () => {
    // Disable button during prediction
    predictBtn.disabled = true;
    predictBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
    
    await predictProfile();
    
    // Re-enable button
    predictBtn.disabled = false;
    predictBtn.innerHTML = '<i class="fas fa-robot"></i><span>Detect Profile Authenticity</span>';
});

// Add input validation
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

// Check API health on page load
async function checkAPIHealth() {
    try {
        const response = await fetch('http://localhost:5000/health');
        if (response.ok) {
            console.log('✅ API is running');
        } else {
            console.warn('⚠️ API health check failed');
        }
    } catch (error) {
        console.warn('⚠️ Could not connect to API. Make sure Flask server is running on port 5000');
    }
}

checkAPIHealth();

// Add keyboard support (Enter key)
document.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !predictBtn.disabled) {
        predictBtn.click();
    }
});