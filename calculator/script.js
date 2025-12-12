let currentInput = '0';
let previousInput = '';
let operation = null;
let memory = 0;
let shouldResetScreen = false;

const display = document.getElementById('display');
const memoryIndicator = document.getElementById('memory-indicator');

function updateDisplay() {
    // Limit display length to avoid overflow, though inputs are scrolling
    if (currentInput.length > 12) {
        display.value = currentInput.substring(0, 12);
    } else {
        display.value = currentInput;
    }
}

function appendNumber(number) {
    if (currentInput === '0' || shouldResetScreen) {
        currentInput = number;
        shouldResetScreen = false;
    } else {
        currentInput += number;
    }
    updateDisplay();
}

function appendDecimal() {
    if (shouldResetScreen) {
        currentInput = '0.';
        shouldResetScreen = false;
        return;
    }
    if (!currentInput.includes('.')) {
        currentInput += '.';
    }
    updateDisplay();
}

function clearAll() {
    currentInput = '0';
    previousInput = '';
    operation = null;
    shouldResetScreen = false;
    updateDisplay();
}

function clearEntry() {
    currentInput = '0';
    updateDisplay();
}

function backspace() {
    if (shouldResetScreen) return;
    if (currentInput.length === 1) {
        currentInput = '0';
    } else {
        currentInput = currentInput.slice(0, -1);
    }
    updateDisplay();
}

function setOperation(op) {
    if (operation !== null) calculate();
    previousInput = currentInput;
    operation = op;
    shouldResetScreen = true;
}

function calculate() {
    if (operation === null || shouldResetScreen) return;
    let result;
    const prev = parseFloat(previousInput);
    const current = parseFloat(currentInput);

    if (isNaN(prev) || isNaN(current)) return;

    switch (operation) {
        case '+':
            result = prev + current;
            break;
        case '-':
            result = prev - current;
            break;
        case '*':
            result = prev * current;
            break;
        case '/':
            if (current === 0) {
                alert("Cannot divide by zero");
                clearAll();
                return;
            }
            result = prev / current;
            break;
        default:
            return;
    }

    // Round to avoid floating point issues
    currentInput = Math.round(result * 100000000) / 100000000 + "";
    operation = null;
    shouldResetScreen = true;
    updateDisplay();
}

function calculateSquareRoot() {
    let current = parseFloat(currentInput);
    if (current < 0) {
        alert("Invalid Input");
        return;
    }
    currentInput = Math.sqrt(current).toString();
    shouldResetScreen = true;
    updateDisplay();
}

function calculatePercentage() {
    // Behavior: if just typing a number and %, divide by 100.
    // If doing operation like 50 + 10%, it usually means 50 + (50 * 0.1)

    // Simple implementation: convert current number to percentage (divide by 100)
    currentInput = (parseFloat(currentInput) / 100).toString();
    shouldResetScreen = true;
    updateDisplay();
}

function handleMemory(action) {
    const current = parseFloat(currentInput);
    switch (action) {
        case 'M+':
            memory += current;
            shouldResetScreen = true;
            break;
        case 'M-':
            memory -= current;
            shouldResetScreen = true;
            break;
        case 'MRC':
            // Usually first press is Recall, second is Clear
            // For simplicity, let's make it recall.
            // Or implementing toggle if needed, but let's stick to recall
            currentInput = memory.toString();
            shouldResetScreen = true;
            updateDisplay();
            return; // Don't hide indicator yet
    }

    // Show/Hide memory indicator
    if (memory !== 0) {
        memoryIndicator.style.visibility = 'visible';
    } else {
        memoryIndicator.style.visibility = 'hidden';
    }
}
