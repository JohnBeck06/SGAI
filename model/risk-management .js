
/**
  * Insured 3 Leg (1 Miss): The payout is 1x, meaning you at least get your bet back if you hit 2 out of 3. The probability of winning with insurance increases because you are allowed to miss one and still break even. This option minimizes risk.
  *Insured 4 Leg (1 Miss): The payout is 1.5x, meaning you get a slight profit even if you miss one pick. The probability of hitting 3 out of 4 is higher than hitting 4 out of 4, making this a balanced choice for moderate risk and moderate reward.
  *Insured 5 Leg (1 Miss): The payout is 2.5x, which is appealing if you think you can get 4 out of 5 picks right. While the risk is higher, the potential reward is also better. However, the probability of hitting 4 out of 5 is lower than hitting 3 out of 4.
*/



// Probability Scenarios
const totalBets = 10; // Number of bets
const probMiss = 0.7; // Probability that a bet misses
const prob5LeggerHit = 0.1; // Probability of hitting a 5-legger
const prob1Off5Legger = 0.2; // Probability of hitting a 1-off 5-legger

// Payouts for different scenarios
const betAmount = 102;
const investment = betAmount*totalBets; // Initial investment amount
const payout5Legger = 10*betAmount; // Payout for a 5-legger hit
const payout1Off5Legger = 2.5*betAmount; // Payout for a 1-off hit
const payoutMiss = 0; // Payout for a miss

// Combination function to calculate scenarios
function combination(n, k) {
    if (k > n) return 0;
    if (k === 0 || k === n) return 1;
    let result = 1;
    for (let i = 1; i <= k; i++) {
        result *= (n - (k - i)) / i;
    }
    return result;
}

// Function to calculate the probability and payout of a specific scenario
function calculateScenarioProbability(k1, k2, k3) {
    const prob = combination(totalBets, k1) * Math.pow(prob5LeggerHit, k1) * combination(totalBets - k1, k2) * Math.pow(prob1Off5Legger, k2) * combination(totalBets - k1 - k2, k3) * Math.pow(probMiss, k3);
    const payout = (k1 * payout5Legger) + (k2 * payout1Off5Legger) + (k3 * payoutMiss);
    const profit = payout - investment;
    return {scenario: `5-legger hits: ${k1}, 1-off hits: ${k2}, Misses: ${k3}`, probability: prob, payout: payout, profit: profit};
}

// Collect all possible scenarios with their probabilities, payouts, and profits
let probabilities = [];
for (let i = 0; i <= totalBets; i++) { // 5-legger hits
    for (let j = 0; j <= totalBets - i; j++) { // 1-off hits
        const misses = totalBets - i - j;
        probabilities.push(calculateScenarioProbability(i, j, misses));
    }
}

// Sort scenarios by probability in descending order
probabilities.sort((a, b) => b.probability - a.probability);

// Calculate the overall probability of making a profit and the average profit
let profitProbability = 0;
let totalExpectedProfit = 0;

for (const item of probabilities) {
    if (item.profit > 0) {
        profitProbability += item.probability;
    }
    totalExpectedProfit += item.probability * item.profit;
}

console.log(`Overall Probability of Making a Profit: ${(profitProbability * 100).toFixed(10)}%`);
console.log(`Average Expected Profit: $${totalExpectedProfit.toFixed(10)}`);

// Display sorted probabilities with 10 decimal places, payout, and profit
for (const item of probabilities) {
    console.log(`Scenario: ${item.scenario} => Probability: ${(item.probability * 100).toFixed(10)}% | Payout: $${item.payout} | Profit: $${item.profit}`);
}
