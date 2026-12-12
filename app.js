// LoanSense AI — browser-side Logistic Regression + illustrative financial rules.
// Keep these values synchronized with the trained Python model.
const SCALER_MEAN = [85818.429167, 559.177083, 251479.395833, 4.254690, 0.308333, 0.370833];
const SCALER_SCALE = [42240.976044, 155.899837, 140809.141919, 4.277155, 0.461805, 0.483028];
const COEF = [1.608054, 3.166321, -1.553622, 0.312045, -0.293842, -2.945177];
const INTERCEPT = -1.187694;

const CREDIT_SCORE_STORAGE_KEY = "loansense_credit_score";
const HYBRID_RULES = {
  minCreditScore: 550,
  maxLoanToIncome: 4.5,
  approveProbability: 0.70,
  rejectProbability: 0.30
};

const FALLBACK_RATES = {
  USD: 1, EUR: 0.92, GBP: 0.79, INR: 83.5, JPY: 149.5, CAD: 1.36, AUD: 1.52
};
let currencyRates = { ...FALLBACK_RATES };

const $ = (id) => document.getElementById(id);

function restoreSavedCreditScore() {
  try {
    const saved = localStorage.getItem(CREDIT_SCORE_STORAGE_KEY);
    if (saved !== null && $("input-credit")) $("input-credit").value = saved;
  } catch (_) {
    // Local storage is optional; the form remains usable without it.
  }
}

function persistCreditScore() {
  try {
    const value = $("input-credit").value;
    if (value !== "") localStorage.setItem(CREDIT_SCORE_STORAGE_KEY, value);
  } catch (_) {
    // Ignore storage restrictions.
  }
}

async function loadCurrencyRates() {
  try {
    const symbols = Object.keys(FALLBACK_RATES).filter((code) => !["USD", "INR"].includes(code)).join(",");
    const response = await fetch(`https://api.frankfurter.app/latest?base=USD&symbols=${symbols}`);
    if (!response.ok) throw new Error("Exchange-rate service unavailable");
    const data = await response.json();
    currencyRates = { USD: 1, ...data.rates };
  } catch (_) {
    // Use the fallback rates if the service is unavailable.
  }
}

function convertToUSD(amount, currencyCode) {
  const rate = currencyRates[currencyCode] || FALLBACK_RATES[currencyCode] || 1;
  return amount / rate;
}

function updateCurrencySymbols() {
  const select = $("input-currency");
  const symbol = select.options[select.selectedIndex].dataset.symbol || "$";
  $("income-currency-symbol").textContent = symbol;
  $("loan-currency-symbol").textContent = symbol;
}

function sigmoid(value) {
  return 1 / (1 + Math.exp(-value));
}

function predictApproval(income, credit, loan, employment) {
  const selfEmployed = employment === "self" ? 1 : 0;
  const unemployed = employment === "unemployed" ? 1 : 0;
  const loanToIncome = loan / income;
  const rawFeatures = [income, credit, loan, loanToIncome, selfEmployed, unemployed];
  const scaled = rawFeatures.map((value, index) =>
    (value - SCALER_MEAN[index]) / SCALER_SCALE[index]
  );

  let score = INTERCEPT;
  const contributions = scaled.map((value, index) => {
    const contribution = value * COEF[index];
    score += contribution;
    return contribution;
  });

  return {
    probApproved: sigmoid(score),
    incomeContribution: contributions[0],
    creditContribution: contributions[1],
    loanContribution: contributions[2],
    dtiContribution: contributions[3]
  };
}

function getHybridDecision(probability, income, credit, loan) {
  const loanToIncome = loan / income;
  const flags = [];

  if (credit < HYBRID_RULES.minCreditScore) {
    flags.push("Credit score is below the demo review threshold.");
  }
  if (loanToIncome > HYBRID_RULES.maxLoanToIncome) {
    flags.push("Requested loan is high compared with annual income.");
  }

  if (flags.length) {
    return {
      status: "Manual Review",
      reasons: flags,
      ruleChecks: [
        { label: `Credit score ${credit} (demo threshold: ${HYBRID_RULES.minCreditScore})`, passed: credit >= HYBRID_RULES.minCreditScore },
        { label: `Loan-to-income ratio ${loanToIncome.toFixed(2)} (demo limit: ${HYBRID_RULES.maxLoanToIncome})`, passed: loanToIncome <= HYBRID_RULES.maxLoanToIncome }
      ]
    };
  }

  const ruleChecks = [
    { label: `Credit score ${credit} meets the demo threshold.`, passed: true },
    { label: `Loan-to-income ratio ${loanToIncome.toFixed(2)} is within the demo limit.`, passed: true }
  ];

  if (probability >= HYBRID_RULES.approveProbability) {
    return {
      status: "Approved",
      reasons: ["The model probability and configured demo checks support approval."],
      ruleChecks
    };
  }
  if (probability <= HYBRID_RULES.rejectProbability) {
    return {
      status: "Rejected",
      reasons: ["The model estimates a low approval probability after the configured checks."],
      ruleChecks
    };
  }
  return {
    status: "Manual Review",
    reasons: ["The model probability is in the review range; additional assessment is recommended."],
    ruleChecks
  };
}

function impactLabel(value) {
  if (value > 1) return "High";
  if (value > 0.4) return "Moderate";
  return "Low";
}

function barWidth(value) {
  return `${Math.min(100, Math.max(8, value * 35))}%`;
}

function setDriver(name, contribution) {
  const absolute = Math.abs(contribution);
  $(`driver-${name}-label`).textContent = impactLabel(absolute);
  $(`driver-${name}-bar`).style.width = barWidth(absolute);
}

function renderDecision(result, decision) {
  const badge = $("decision-badge");
  const riskLevel = $("risk-level");
  const riskBar = $("risk-bar");
  const probability = result.probApproved;
  const riskPercent = (1 - probability) * 100;

  badge.textContent = decision.status;
  badge.className = "decision-badge " +
    (decision.status === "Approved" ? "approved" :
      decision.status === "Rejected" ? "rejected" : "review");

  if (decision.status === "Approved") {
    riskLevel.textContent = "Lower model-indicated risk";
    riskLevel.className = "low";
    riskBar.className = "low";
  } else if (decision.status === "Rejected") {
    riskLevel.textContent = "Higher model-indicated risk";
    riskLevel.className = "high";
    riskBar.className = "high";
  } else {
    riskLevel.textContent = "Review required";
    riskLevel.className = "";
    riskBar.className = "";
  }

  riskBar.style.width = `${Math.max(3, Math.min(100, riskPercent))}%`;
  $("conf-score").textContent = `${(probability * 100).toFixed(1)}%`;
  $("decision-reason").textContent = decision.reasons.join(" ");

  setDriver("credit", result.creditContribution);
  setDriver("income", result.incomeContribution);
  setDriver("loan", result.loanContribution);
  setDriver("dti", result.dtiContribution);

  $("rule-list").replaceChildren();
  decision.ruleChecks.forEach((check) => {
    const item = document.createElement("li");
    item.textContent = check.label;
    if (!check.passed) item.classList.add("flag");
    $("rule-list").appendChild(item);
  });
}

function validateInputs(income, credit, loan) {
  if (!Number.isFinite(income) || income <= 0) return "Enter an annual income greater than zero.";
  if (!Number.isFinite(loan) || loan <= 0) return "Enter a loan amount greater than zero.";
  if (!Number.isFinite(credit) || credit < 300 || credit > 850) return "Credit score must be between 300 and 850.";
  return "";
}

function initialiseNavigation() {
  const menuButton = $("menu-toggle");
  const nav = document.querySelector(".main-nav");
  menuButton.addEventListener("click", () => {
    const isOpen = nav.classList.toggle("open");
    menuButton.setAttribute("aria-expanded", String(isOpen));
  });
  nav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      nav.classList.remove("open");
      menuButton.setAttribute("aria-expanded", "false");
    });
  });
}

function initialiseApp() {
  $("current-year").textContent = new Date().getFullYear();
  restoreSavedCreditScore();
  $("input-credit").addEventListener("change", persistCreditScore);
  $("input-currency").addEventListener("change", updateCurrencySymbols);
  updateCurrencySymbols();
  loadCurrencyRates();
  initialiseNavigation();

  $("prediction-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const currency = $("input-currency").value;
    const incomeRaw = Number.parseFloat($("input-income").value);
    const loanRaw = Number.parseFloat($("input-loan").value);
    const credit = Number.parseFloat($("input-credit").value);
    const employment = $("input-employment").value;

    const error = validateInputs(incomeRaw, credit, loanRaw);
    $("form-error").textContent = error;
    if (error) return;

    const income = convertToUSD(incomeRaw, currency);
    const loan = convertToUSD(loanRaw, currency);
    if (!Number.isFinite(income) || !Number.isFinite(loan) || income <= 0) {
      $("form-error").textContent = "Unable to convert these amounts. Check the values and try again.";
      return;
    }

    const result = predictApproval(income, credit, loan, employment);
    const decision = getHybridDecision(result.probApproved, income, credit, loan);

    $("sim-id").textContent = `LS-${Math.floor(100000 + Math.random() * 900000)}`;
    renderDecision(result, decision);
    $("result-empty").hidden = true;
    $("result-content").hidden = false;
  });
}

document.addEventListener("DOMContentLoaded", initialiseApp);
