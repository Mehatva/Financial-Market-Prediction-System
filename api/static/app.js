// Vanilla JS logic for the Live Prediction Dashboard

document.addEventListener('DOMContentLoaded', () => {
    // --- Clock ---
    const clockEl = document.getElementById('liveClock');
    setInterval(() => {
        const now = new Date();
        clockEl.textContent = now.toISOString().split('T')[1].split('.')[0] + ' UTC';
    }, 1000);

    // --- DOM Elements ---
    const runBtn = document.getElementById('runBtn');
    const tickerInput = document.getElementById('tickerInput');
    const intervalSelect = document.getElementById('intervalSelect');
    
    const overlay = document.getElementById('loadingOverlay');
    const resultsGrid = document.getElementById('resultsGrid');
    
    const valPrice = document.getElementById('valPrice');
    const valVolume = document.getElementById('valVolume');
    const valSentiment = document.getElementById('valSentiment');
    
    const signalBox = document.getElementById('signalBox');
    const valConfidence = document.getElementById('valConfidence');
    const confidenceFill = document.getElementById('confidenceFill');
    const valEdge = document.getElementById('valEdge');
    const valCoverage = document.getElementById('valCoverage');
    
    const matrixTableBody = document.querySelector('#matrixTable tbody');
    
    // --- Chart Global Variables ---
    let lwChart = null;
    let candleSeries = null;

    // --- Interaction ---
    runBtn.addEventListener('click', async () => {
        const ticker = tickerInput.value.trim().toUpperCase();
        const interval = intervalSelect.value;
        const period = interval === '1d' ? '5y' : (interval === '1h' ? '730d' : '60d');

        if (!ticker) return;

        // UI Loading State
        overlay.classList.remove('hidden');
        resultsGrid.classList.add('hidden');
        runBtn.disabled = true;

        try {
            // Note: API is hosted on the same server, so relative path works.
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ ticker, interval, period })
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || 'Prediction failed');
            }

            const data = await response.json();
            renderResults(data);

        } catch (error) {
            alert(`Error running pipeline: ${error.message}`);
        } finally {
            overlay.classList.add('hidden');
            runBtn.disabled = false;
        }
    });

    // --- Rendering ---
    function renderResults(data) {
        // 1. Context Panel
        valPrice.textContent = `$${data.latest_price.toFixed(2)}`;
        valVolume.textContent = data.latest_volume.toLocaleString();
        
        // Sentiment formatting
        const sentScore = data.sentiment_score;
        let sentText = 'NEUTRAL';
        if (sentScore > 0.05) sentText = 'BULLISH';
        if (sentScore < -0.05) sentText = 'BEARISH';
        valSentiment.textContent = `${sentText} (${sentScore.toFixed(2)})`;

        // 2. Extract Ensemble Data for Primary Signal
        const metrics = data.model_metrics;
        const ensemble = metrics["Ensemble Voter"];
        
        const liveDirection = ensemble.prediction === 1 ? 'BULLISH' : 'BEARISH';
        const liveConfidence = ensemble.confidence * 100;

        // Signal Box
        signalBox.className = 'signal-box'; // reset
        if (ensemble.is_confident) {
            signalBox.textContent = `STRONG ${liveDirection} SIGNAL`;
            signalBox.classList.add(liveDirection.toLowerCase());
        } else {
            signalBox.textContent = `WEAK SIGNAL (NO TRADE)`;
            signalBox.classList.add('neutral');
        }

        // Confidence Meter
        valConfidence.textContent = `${liveConfidence.toFixed(1)}%`;
        confidenceFill.style.width = `${liveConfidence}%`;

        // Edge Subtext
        valEdge.textContent = data.ensemble_confident_accuracy + ' ACCURACY';
        valCoverage.textContent = `Fires on ${data.ensemble_signal_coverage} of bars`;

        // 3. Matrix Table
        matrixTableBody.innerHTML = '';
        
        // Custom sort order placing Ensemble at top
        const orderedNames = ["Ensemble Voter", "Candle Pattern GBM", "LSTM Neural Net", "Candle CNN", "Random Forest", "Gradient Boosting", "Logistic Regression"];
        
        orderedNames.forEach(name => {
            if (!metrics[name]) return;
            const m = metrics[name];
            
            const tr = document.createElement('tr');
            
            // Highlight ensemble
            const nameCell = document.createElement('td');
            nameCell.textContent = name;
            if (name === "Ensemble Voter") nameCell.style.color = "var(--accent-orange)";
            tr.appendChild(nameCell);

            const predCell = document.createElement('td');
            predCell.className = 'right';
            predCell.textContent = m.prediction === 1 ? 'BULLISH' : 'BEARISH';
            if (m.prediction === 1) predCell.style.color = 'var(--status-green)';
            if (m.prediction === 0) predCell.style.color = 'var(--status-red)';
            tr.appendChild(predCell);

            const confCell = document.createElement('td');
            confCell.className = 'right';
            confCell.textContent = `${(m.confidence * 100).toFixed(1)}%`;
            tr.appendChild(confCell);

            const sigCell = document.createElement('td');
            sigCell.className = 'right';
            sigCell.textContent = m.is_confident ? 'ACTIVE' : 'IGNORE';
            if (m.is_confident) sigCell.style.color = 'var(--accent-orange)';
            tr.appendChild(sigCell);

            matrixTableBody.appendChild(tr);
        });
        
        // 4. Render Chart
        if (data.recent_candles && data.recent_candles.length > 0) {
            if (!lwChart) {
                const chartOptions = { 
                    layout: { textColor: '#8c8d92', background: { type: 'solid', color: 'transparent' } },
                    grid: { vertLines: { color: '#24252a' }, horzLines: { color: '#24252a' } },
                    timeScale: { borderColor: '#24252a', timeVisible: true }
                };
                lwChart = LightweightCharts.createChart(document.getElementById('tvChart'), chartOptions);
                candleSeries = lwChart.addCandlestickSeries({
                    upColor: '#38b469', downColor: '#ea4335', 
                    borderVisible: false, wickUpColor: '#38b469', wickDownColor: '#ea4335'
                });
                
                // Optional: resize observer
                new ResizeObserver(entries => {
                    if (entries.length === 0 || entries[0].target !== document.getElementById('tvChart')) return;
                    const newRect = entries[0].contentRect;
                    lwChart.applyOptions({ width: newRect.width, height: newRect.height });
                }).observe(document.getElementById('tvChart'));
            }
            candleSeries.setData(data.recent_candles);
            lwChart.timeScale().fitContent();
        }

        // Show the grid
        resultsGrid.classList.remove('hidden');
    }
});
