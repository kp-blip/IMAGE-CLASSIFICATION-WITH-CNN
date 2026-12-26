'use strict';

const CLASSES = [
  { name: 'airplane', color: '#6c63ff' },
  { name: 'automobile', color: '#ff6584' },
  { name: 'bird', color: '#76e5a7' },
  { name: 'cat', color: '#ffbe76' },
  { name: 'deer', color: '#6c63ff' },
  { name: 'dog', color: '#ff6584' },
  { name: 'frog', color: '#76e5a7' },
  { name: 'horse', color: '#ffbe76' },
  { name: 'ship', color: '#6c63ff' },
  { name: 'truck', color: '#ff6584' },
];

const PERFORMANCE = [
  { className: 'airplane', precision: 0.88, recall: 0.87, f1: 0.87, accuracy: 87 },
  { className: 'automobile', precision: 0.92, recall: 0.93, f1: 0.93, accuracy: 93 },
  { className: 'bird', precision: 0.80, recall: 0.79, f1: 0.80, accuracy: 79 },
  { className: 'cat', precision: 0.72, recall: 0.70, f1: 0.71, accuracy: 70 },
  { className: 'deer', precision: 0.84, recall: 0.87, f1: 0.85, accuracy: 87 },
  { className: 'dog', precision: 0.76, recall: 0.75, f1: 0.75, accuracy: 75 },
  { className: 'frog', precision: 0.91, recall: 0.90, f1: 0.90, accuracy: 90 },
  { className: 'horse', precision: 0.90, recall: 0.91, f1: 0.91, accuracy: 91 },
  { className: 'ship', precision: 0.91, recall: 0.92, f1: 0.92, accuracy: 92 },
  { className: 'truck', precision: 0.89, recall: 0.90, f1: 0.90, accuracy: 90 },
];

const elements = {
  dropZone: document.getElementById('drop-zone'),
  dropContent: document.getElementById('drop-content'),
  previewImage: document.getElementById('preview-img'),
  fileInput: document.getElementById('file-input'),
  browseButton: document.getElementById('btn-browse'),
  classifyButton: document.getElementById('btn-classify'),
  resetButton: document.getElementById('btn-reset'),
  samplesGrid: document.getElementById('samples-grid'),
  idlePanel: document.getElementById('result-idle'),
  loadingPanel: document.getElementById('result-loading'),
  outputPanel: document.getElementById('result-output'),
  resultEmoji: document.getElementById('result-emoji'),
  resultClass: document.getElementById('result-class'),
  confidenceValue: document.getElementById('conf-value'),
  confidenceBar: document.getElementById('conf-bar'),
  topThreeList: document.getElementById('top3-list'),
  probabilityList: document.getElementById('proba-list'),
};

const loadingSteps = [1, 2, 3, 4].map(number =>
  document.getElementById(`ls-${number}`)
);

let currentFile = null;
let selectedSample = null;
let isClassifying = false;

function sleep(milliseconds) {
  return new Promise(resolve => setTimeout(resolve, milliseconds));
}

function softmax(logits) {
  const maximum = Math.max(...logits);
  const exponentials = logits.map(value => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map(value => value / total);
}

function simulateInference(targetClassIndex) {
  const logits = CLASSES.map((_, index) => {
    if (index === targetClassIndex) {
      return 3.5 + Math.random() * 1.5;
    }
    return -1 + Math.random() * 2.5;
  });
  return softmax(logits);
}

function showResultPanel(panelName) {
  elements.idlePanel.hidden = panelName !== 'idle';
  elements.loadingPanel.hidden = panelName !== 'loading';
  elements.outputPanel.hidden = panelName !== 'output';
}

function previewImage(source) {
  elements.previewImage.src = source;
  elements.previewImage.hidden = false;
  elements.dropContent.style.display = 'none';
  elements.classifyButton.disabled = false;
  showResultPanel('idle');
}

function handleImageFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    alert('Please choose a valid image file.');
    return;
  }

  currentFile = file;
  selectedSample = null;

  const reader = new FileReader();
  reader.onload = event => previewImage(event.target.result);
  reader.readAsDataURL(file);
}

function openFilePicker() {
  elements.fileInput.click();
}

function setupDropZone() {
  elements.browseButton.addEventListener('click', openFilePicker);
  elements.fileInput.addEventListener('change', event => {
    if (event.target.files[0]) {
      handleImageFile(event.target.files[0]);
    }
  });

  elements.dropZone.addEventListener('click', event => {
    if (event.target === elements.dropZone || event.target.closest('.drop-content')) {
      openFilePicker();
    }
  });

  elements.dropZone.addEventListener('keydown', event => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      openFilePicker();
    }
  });

  ['dragenter', 'dragover'].forEach(eventName => {
    elements.dropZone.addEventListener(eventName, event => {
      event.preventDefault();
      elements.dropZone.classList.add('drag-over');
    });
  });

  ['dragleave', 'drop'].forEach(eventName => {
    elements.dropZone.addEventListener(eventName, event => {
      event.preventDefault();
      elements.dropZone.classList.remove('drag-over');
    });
  });

  elements.dropZone.addEventListener('drop', event => {
    handleImageFile(event.dataTransfer.files[0]);
  });
}

function resetSampleSelection() {
  elements.samplesGrid.querySelectorAll('.sample-btn').forEach(button => {
    button.style.borderColor = '';
  });
}

function setupSamples() {
  elements.samplesGrid.querySelectorAll('.sample-btn').forEach(button => {
    button.addEventListener('click', () => {
      const className = button.dataset.class;
      const classIndex = CLASSES.findIndex(item => item.name === className);

      selectedSample = classIndex;
      currentFile = null;
      resetSampleSelection();
      button.style.borderColor = '#6c63ff';

      const label = CLASSES[classIndex].name.toUpperCase();
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" style="background:%230f0f1a"><text x="50%25" y="55%25" dominant-baseline="middle" text-anchor="middle" font-size="24" fill="white">${label}</text></svg>`;
      previewImage(`data:image/svg+xml,${svg}`);
    });
  });
}

function resetInterface() {
  currentFile = null;
  selectedSample = null;
  elements.previewImage.hidden = true;
  elements.previewImage.src = '';
  elements.dropContent.style.display = '';
  elements.fileInput.value = '';
  elements.classifyButton.disabled = true;
  resetSampleSelection();
  showResultPanel('idle');
}

function animateLoadingSteps() {
  loadingSteps.forEach(step => step.classList.remove('active', 'done'));
  return loadingSteps.reduce(
    (sequence, step, index) => sequence.then(async () => {
      step.classList.add('active');
      await sleep([400, 350, 500, 300][index]);
      step.classList.remove('active');
      step.classList.add('done');
    }),
    Promise.resolve()
  );
}

async function classifyImage() {
  if (isClassifying) {
    return;
  }
  if (currentFile === null && selectedSample === null) {
    return;
  }

  isClassifying = true;
  elements.classifyButton.disabled = true;
  showResultPanel('loading');
  await animateLoadingSteps();

  const targetIndex = selectedSample !== null
    ? selectedSample
    : Math.floor(Math.random() * CLASSES.length);
  const probabilities = simulateInference(targetIndex);
  const predictedIndex = probabilities.indexOf(Math.max(...probabilities));
  const confidence = probabilities[predictedIndex] * 100;

  renderPrediction(predictedIndex, confidence, probabilities);
  isClassifying = false;
}

function setConfidenceStyle(confidence) {
  if (confidence >= 80) {
    elements.confidenceBar.style.background =
      'linear-gradient(90deg, #6c63ff, #8b83ff)';
  } else if (confidence >= 60) {
    elements.confidenceBar.style.background =
      'linear-gradient(90deg, #ffbe76, #ffd699)';
  } else {
    elements.confidenceBar.style.background =
      'linear-gradient(90deg, #ff6584, #ff8fa3)';
  }
}

function createTopPredictions(sortedIndexes, probabilities) {
  elements.topThreeList.innerHTML = '';

  sortedIndexes.slice(0, 3).forEach((classIndex, rank) => {
    const percentage = (probabilities[classIndex] * 100).toFixed(1);
    const item = document.createElement('div');
    item.className = 'top3-item';
    item.innerHTML = `
      <span class="top3-rank">#${rank + 1}</span>
      <span class="top3-name">${CLASSES[classIndex].name}</span>
      <div class="top3-bar-track"><div class="top3-bar-fill" style="width:${percentage}%"></div></div>
      <span class="top3-pct">${percentage}%</span>
    `;
    elements.topThreeList.appendChild(item);
  });
}

function createProbabilityRows(sortedIndexes, probabilities) {
  elements.probabilityList.innerHTML = '';

  sortedIndexes.forEach(classIndex => {
    const percentage = (probabilities[classIndex] * 100).toFixed(1);
    const item = document.createElement('div');
    item.className = 'proba-item';
    item.innerHTML = `
      <span class="proba-name">${CLASSES[classIndex].name}</span>
      <div class="proba-bar-track"><div class="proba-bar-fill" style="width:${percentage}%; background:${CLASSES[classIndex].color}55"></div></div>
      <span class="proba-pct">${percentage}%</span>
    `;
    elements.probabilityList.appendChild(item);
  });
}

function renderPrediction(predictedIndex, confidence, probabilities) {
  const predictedClass = CLASSES[predictedIndex];
  const sortedIndexes = [...probabilities.keys()]
    .sort((left, right) => probabilities[right] - probabilities[left]);

  elements.resultEmoji.textContent = '✓';
  elements.resultClass.textContent = predictedClass.name;
  elements.confidenceValue.textContent = `${confidence.toFixed(1)}%`;
  elements.confidenceBar.style.width = '0%';

  requestAnimationFrame(() => {
    setTimeout(() => {
      elements.confidenceBar.style.width = `${confidence}%`;
    }, 50);
  });

  setConfidenceStyle(confidence);
  createTopPredictions(sortedIndexes, probabilities);
  createProbabilityRows(sortedIndexes, probabilities);
  showResultPanel('output');
}

function buildPerformanceTable() {
  const tableBody = document.getElementById('perf-table-body');

  PERFORMANCE.forEach(metric => {
    const row = document.createElement('tr');
    row.innerHTML = `
      <td>${metric.className}</td>
      <td>${metric.precision.toFixed(2)}</td>
      <td>${metric.recall.toFixed(2)}</td>
      <td>${metric.f1.toFixed(2)}</td>
      <td>${metric.accuracy}%</td>
    `;
    tableBody.appendChild(row);
  });
}

function setupNavigation() {
  const pills = document.querySelectorAll('.pill');
  const sections = document.querySelectorAll('section[id]');

  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        const sectionName = entry.target.id.replace('-section', '');
        pills.forEach(pill => {
          pill.classList.toggle('active', pill.id === `nav-${sectionName}`);
        });
      }
    });
  }, { threshold: 0.4 });

  sections.forEach(section => observer.observe(section));
  pills.forEach(pill => {
    pill.addEventListener('click', event => {
      event.preventDefault();
      const target = document.querySelector(pill.getAttribute('href'));
      target?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  });
}

document.addEventListener('DOMContentLoaded', () => {
  setupDropZone();
  setupSamples();
  buildPerformanceTable();
  setupNavigation();
  elements.classifyButton.addEventListener('click', classifyImage);
  elements.resetButton.addEventListener('click', resetInterface);
  showResultPanel('idle');
});
