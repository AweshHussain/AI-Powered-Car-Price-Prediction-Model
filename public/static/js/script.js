// ============================================================================
// Car Price Prediction — Frontend Logic
// ============================================================================

const form         = document.getElementById('predictionForm');
const loader       = document.getElementById('loader');
const resultBox    = document.getElementById('result');
const priceEl      = document.getElementById('price');
const resetBtn     = document.getElementById('resetBtn');
const errorPopup   = document.getElementById('errorPopup');
const errorMessage = document.getElementById('errorMessage');
const errorCloseBtn = document.getElementById('errorCloseBtn');
const insightsBox  = document.getElementById('insights');

let priceCompareChart = null;
let trendChart = null;
let importanceChart = null;
let importanceCache = null; // fetched once, reused across predictions
let modelsByMake = {};      // fetched once from /options

// ----------------------------------------------------------------------------
// Dropdown setup — Brand, Model (cascading), and Kilometers-Driven buckets
// ----------------------------------------------------------------------------

async function initDropdowns() {
    const brandSelect = document.getElementById('brand');
    const modelSelect = document.getElementById('model');
    const kmSelect = document.getElementById('km');

    try {
        const res = await fetch('/options');
        const data = await res.json();
        if (!data.success) return;

        modelsByMake = data.models_by_make || {};

        data.makes.forEach((make) => {
            const opt = document.createElement('option');
            opt.value = make;
            opt.textContent = make;
            brandSelect.appendChild(opt);
        });

        data.km_buckets.forEach((bucket) => {
            const opt = document.createElement('option');
            opt.value = bucket.value;
            opt.textContent = bucket.label;
            kmSelect.appendChild(opt);
        });
    } catch (err) {
        showError('Could not load form options. Please refresh the page.');
    }
}

document.getElementById('brand').addEventListener('change', (e) => {
    const modelSelect = document.getElementById('model');
    const models = modelsByMake[e.target.value] || [];

    modelSelect.innerHTML = '';
    if (models.length === 0) {
        modelSelect.innerHTML = '<option value="" disabled selected>No models found</option>';
        modelSelect.disabled = true;
        return;
    }

    modelSelect.innerHTML = '<option value="" disabled selected>Select model</option>';
    models.forEach((model) => {
        const opt = document.createElement('option');
        opt.value = model;
        opt.textContent = model;
        modelSelect.appendChild(opt);
    });
    modelSelect.disabled = false;
});

initDropdowns();

// ----------------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------------

function formatINR(amount) {
    return '₹ ' + Number(amount).toLocaleString('en-IN');
}

function showError(message) {
    errorMessage.textContent = message || 'Something went wrong. Please try again.';
    errorPopup.classList.remove('hidden');
}

function chartColors() {
    return {
        blue: '#4f8ef7',
        teal: '#2dd4bf',
        amber: '#f5b942',
        red: '#f4635f',
        grid: 'rgba(255,255,255,0.06)',
        text: '#93a0b8',
    };
}

// The backend's feature-importance categories are internal engineering names
// (e.g. "Model_grouped" is Model with rare values bucketed into "Other" for
// the model; "Car_Age" is derived from Year). Map them to clean display
// labels so the chart never leaks internal naming to the user.
const FEATURE_LABEL_OVERRIDES = {
    'Model_grouped': 'Model',
    'Car_Age': 'Car Age',
};

function prettifyFeatureLabel(feature) {
    if (FEATURE_LABEL_OVERRIDES[feature]) {
        return FEATURE_LABEL_OVERRIDES[feature];
    }
    return feature;
}

// ----------------------------------------------------------------------------
// Form submission
// ----------------------------------------------------------------------------

form.addEventListener('submit', async (e) => {
    e.preventDefault();

    const payload = {
        brand:        document.getElementById('brand').value.trim(),
        model:        document.getElementById('model').value.trim(),
        year:         document.getElementById('year').value,
        km_driven:    document.getElementById('km').value,
        fuel:         document.getElementById('fuel').value,
        seller_type:  document.getElementById('seller').value,
        transmission: document.getElementById('transmission').value,
        owner:        document.getElementById('owner').value,
        engine:       document.getElementById('engine').value,
        max_power:    document.getElementById('power').value,
        seats:        document.getElementById('seats').value,
    };

    form.classList.add('hidden');
    loader.classList.remove('hidden');

    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        const data = await res.json();

        loader.classList.add('hidden');

        if (!data.success) {
            form.classList.remove('hidden');
            showError(data.error);
            return;
        }

        priceEl.textContent = formatINR(data.predicted_price);
        resultBox.classList.remove('hidden');

        await renderInsights(payload.brand, data.predicted_price, data.market);

    } catch (err) {
        loader.classList.add('hidden');
        form.classList.remove('hidden');
        showError('Could not reach the server. Please check your connection and try again.');
    }
});

resetBtn.addEventListener('click', () => {
    resultBox.classList.add('hidden');
    insightsBox.classList.add('hidden');
    form.classList.remove('hidden');
    form.reset();
});

errorCloseBtn.addEventListener('click', () => {
    errorPopup.classList.add('hidden');
});

// ----------------------------------------------------------------------------
// Market Insights rendering
// ----------------------------------------------------------------------------

async function renderInsights(brand, predictedPrice, market) {
    if (!market || !market.available) {
        insightsBox.classList.add('hidden');
        return;
    }

    document.getElementById('insightBrandName').textContent = brand || 'this brand';
    insightsBox.classList.remove('hidden');

    // Each piece renders independently — a failure in one (e.g. Chart.js
    // failing to load from the CDN) must not prevent the others from showing.
    safeRun(() => renderGauge(market.percentile, market.position_label, market.brand_stats, market.used_all_makes_fallback));
    safeRun(() => renderPriceCompareChart(predictedPrice, market.brand_stats));
    safeRun(() => renderTrendChart(market.price_by_year));
    safeRun(() => renderSimilarTable(market.similar_cars));
    await safeRunAsync(() => renderImportanceChart());

    insightsBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function safeRun(fn) {
    try {
        fn();
    } catch (err) {
        console.error('Insights render error:', err);
    }
}

async function safeRunAsync(fn) {
    try {
        await fn();
    } catch (err) {
        console.error('Insights render error:', err);
    }
}

function chartsAvailable() {
    return typeof Chart !== 'undefined';
}

function renderGauge(percentile, label, brandStats, usedFallback) {
    const marker = document.getElementById('gaugeMarker');
    const gaugeLabel = document.getElementById('gaugeLabel');
    const gaugeSub = document.getElementById('gaugeSub');

    const clamped = Math.max(2, Math.min(98, percentile));
    marker.style.left = clamped + '%';
    gaugeLabel.textContent = label;

    let sub = `Higher than ${percentile.toFixed(0)}% of ${brandStats.count.toLocaleString('en-IN')} comparable listings`;
    if (usedFallback) {
        sub = `Not enough same-brand listings — compared against ${brandStats.count.toLocaleString('en-IN')} listings across all brands`;
    }
    gaugeSub.textContent = sub;
}

function renderPriceCompareChart(predictedPrice, brandStats) {
    const ctx = document.getElementById('priceCompareChart');
    const c = chartColors();

    if (priceCompareChart) priceCompareChart.destroy();
    if (!chartsAvailable()) {
        ctx.parentElement.innerHTML = '<p class="chart-fallback">Chart library unavailable — install/reload to see this chart.</p>';
        return;
    }

    priceCompareChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Market Min', 'Predicted', 'Market Avg', 'Market Max'],
            datasets: [{
                data: [brandStats.min, predictedPrice, brandStats.avg, brandStats.max],
                backgroundColor: [c.grid, c.teal, c.blue, c.grid],
                borderRadius: 6,
                borderSkipped: false,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: (ctx) => formatINR(ctx.raw),
                    },
                },
            },
            scales: {
                x: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
                y: {
                    ticks: {
                        color: c.text,
                        callback: (v) => '₹' + (v / 100000).toFixed(1) + 'L',
                    },
                    grid: { color: c.grid },
                },
            },
        },
    });
}

function renderTrendChart(priceByYear) {
    const ctx = document.getElementById('trendChart');
    const c = chartColors();

    if (trendChart) trendChart.destroy();
    if (!chartsAvailable()) {
        ctx.parentElement.innerHTML = '<p class="chart-fallback">Chart library unavailable — install/reload to see this chart.</p>';
        return;
    }

    if (!priceByYear || priceByYear.length < 2) {
        return;
    }

    trendChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: priceByYear.map((p) => p.year),
            datasets: [{
                data: priceByYear.map((p) => p.avg_price),
                borderColor: c.teal,
                backgroundColor: 'rgba(45,212,191,0.12)',
                fill: true,
                tension: 0.35,
                pointRadius: 2,
                pointBackgroundColor: c.teal,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: { callbacks: { label: (ctx) => formatINR(ctx.raw) } },
            },
            scales: {
                x: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
                y: {
                    ticks: {
                        color: c.text,
                        callback: (v) => '₹' + (v / 100000).toFixed(1) + 'L',
                    },
                    grid: { color: c.grid },
                },
            },
        },
    });
}

async function renderImportanceChart() {
    const ctx = document.getElementById('importanceChart');
    const c = chartColors();
    const caveat = document.getElementById('importanceCaveat');

    try {
        if (!importanceCache) {
            const res = await fetch('/feature-importance');
            importanceCache = await res.json();
        }

        if (!importanceCache.success) return;

        if (importanceChart) importanceChart.destroy();
        if (!chartsAvailable()) {
            ctx.parentElement.innerHTML = '<p class="chart-fallback">Chart library unavailable — install/reload to see this chart.</p>';
            return;
        }

        const items = importanceCache.importances;
        importanceChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: items.map((i) => prettifyFeatureLabel(i.feature)),
                datasets: [{
                    data: items.map((i) => i.importance_pct),
                    backgroundColor: items.map((i) => (i.collected_by_form ? c.blue : c.grid)),
                    borderRadius: 6,
                    borderSkipped: false,
                }],
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: { callbacks: { label: (ctx) => ctx.raw + '%' } },
                },
                scales: {
                    x: { ticks: { color: c.text, callback: (v) => v + '%' }, grid: { color: c.grid } },
                    y: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
                },
            },
        });

        if (importanceCache.not_collected_pct > 0) {
            caveat.textContent =
                `Heads up: ${importanceCache.not_collected_pct}% of this model's predictive power comes from ` +
                `fields this form doesn't currently collect (car dimensions, drivetrain, etc.), so real-world ` +
                `accuracy is capped until those are added.`;
            caveat.classList.remove('hidden');
        }
    } catch (err) {
        // Non-critical — silently skip the importance chart if this fails
        caveat.classList.add('hidden');
    }
}

function renderSimilarTable(cars) {
    const tbody = document.getElementById('similarTableBody');
    tbody.innerHTML = '';

    if (!cars || cars.length === 0) {
        tbody.innerHTML = '<tr><td colspan="6">No comparable listings found.</td></tr>';
        return;
    }

    cars.forEach((car) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `
            <td>${car.make}</td>
            <td>${car.model}</td>
            <td>${car.year}</td>
            <td>${car.km.toLocaleString('en-IN')}</td>
            <td>${car.fuel}</td>
            <td>${formatINR(car.price)}</td>
        `;
        tbody.appendChild(tr);
    });
}

// ----------------------------------------------------------------------------
// Scroll-to-top button + scroll progress bar (kept from original UI)
// ----------------------------------------------------------------------------

const scrollTopBtn = document.getElementById('scrollTop');
const progressBar = document.querySelector('.scroll-progress');

window.addEventListener('scroll', () => {
    const scrolled = window.scrollY;
    const height = document.documentElement.scrollHeight - window.innerHeight;
    const pct = height > 0 ? (scrolled / height) * 100 : 0;
    if (progressBar) progressBar.style.width = pct + '%';
    if (scrollTopBtn) scrollTopBtn.classList.toggle('hidden', scrolled < 300);
});

if (scrollTopBtn) {
    scrollTopBtn.addEventListener('click', () => {
        window.scrollTo({ top: 0, behavior: 'smooth' });
    });
}
