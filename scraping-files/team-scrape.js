import puppeteer from 'puppeteer-extra';
import StealthPlugin from 'puppeteer-extra-plugin-stealth';
import fs from 'fs';
import { createObjectCsvWriter } from 'csv-writer';

puppeteer.use(StealthPlugin());

let browser;

const nbaTeams = [
    "ATL", "BOS", "BRK", "CHO", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
    "OKC", "ORL", "PHI", "PHO", "POR", "SAC", "SAS", "TOR", "UTA", "WAS"
];

const launchBrowser = async () => {
    if (!browser) {
        browser = await puppeteer.launch({
            headless: true,
            args: [
                '--no-sandbox',
                '--disable-setuid-sandbox',
                '--disable-dev-shm-usage',
                '--disable-gpu',
                '--window-size=1280,800',
                '--enable-features=NetworkService,NetworkServiceInProcess',
                '--disable-blink-features=AutomationControlled'
            ]
        });
    }
    return browser;
};

const gotoWithRetry = async (page, url, retries = 3, delay = 2000) => {
    for (let i = 0; i < retries; i++) {
        try {
            await page.setUserAgent(
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36'
            );

            await page.setExtraHTTPHeaders({
                'Accept-Language': 'en-US,en;q=0.9',
                'Referer': 'https://www.google.com/',
            });

            await page.goto(url, { waitUntil: 'load', timeout: 90000 });

            if (await page.content()) return;

        } catch (error) {
            console.warn(`Retry ${i + 1} for ${url} failed: ${error.message}`);
            await new Promise(resolve => setTimeout(resolve, delay + Math.random() * 1000));
        }
    }
    throw new Error(`Failed to load ${url} after ${retries} retries.`);
};

const getTeamGameStats = async (browser, year) => {
    const allTeamStats = [];

    const promises = nbaTeams.map(async (team) => {
        for (let attempt = 0; attempt < 3; attempt++) {
            try {
                const page = await browser.newPage();
                const teamURL = `https://www.basketball-reference.com/teams/${team}/${year}.html`;

                await gotoWithRetry(page, teamURL);

                const teamStats = await page.evaluate((team, year) => {
                    const extractNumber = (text) => parseFloat(text.replace(/[^0-9.-]+/g, "")) || null;

                    const metaElements = [...document.querySelectorAll("#meta > div:nth-child(2) > p")].map(el => el.textContent.trim());
                    
                    const srsMatch = metaElements.find(el => el.includes("SRS:"))?.match(/SRS: ([\d.-]+)/);
                    const paceMatch = metaElements.find(el => el.includes("Pace:"))?.match(/Pace: ([\d.-]+)/);
                    const offRtgMatch = metaElements.find(el => el.includes("Off Rtg:"))?.match(/Off Rtg: ([\d.-]+)/);
                    const defRtgMatch = metaElements.find(el => el.includes("Def Rtg:"))?.match(/Def Rtg: ([\d.-]+)/);

                    return {
                        team,
                        year,
                        srs: extractNumber(srsMatch?.[1] || ""),
                        pace: extractNumber(paceMatch?.[1] || ""),
                        off_rtg: extractNumber(offRtgMatch?.[1] || ""),
                        def_rtg: extractNumber(defRtgMatch?.[1] || "")
                    };
                }, team, year);

                if (teamStats && teamStats.team) {
                    allTeamStats.push(teamStats);
                    break;
                } else {
                    console.warn(`Data for ${team} could not be extracted.`);
                }
                await page.close();

            } catch (error) {
                console.error(`Error fetching stats for ${team}: ${error.message}`);
            }
        }
    });

    await Promise.all(promises);

    const collectedTeams = allTeamStats.map(stat => stat.team);
    const missingTeams = nbaTeams.filter(team => !collectedTeams.includes(team));
    if (missingTeams.length > 0) {
        console.warn(`Missing teams: ${missingTeams.join(', ')}`);
    }

    return allTeamStats;
};

const exportFinalData = async (browser, startYear, endYear) => {
    try {
        const years = Array.from({ length: endYear - startYear + 1 }, (_, i) => startYear + i);

        const allData = [];

        for (const year of years) {
            console.log(`Fetching data for the year ${year}`);
            const yearData = await getTeamGameStats(browser, year);
            allData.push(...yearData);
        }

        if (allData.length > 0) {
            const fileName = `./csv-files/team_stats.csv`;
            await exportDataAsCSV(allData, fileName);
        } else {
            console.warn("No data collected for the specified range of years.");
        }

    } catch (error) {
        console.error("Error exporting final data:", error);
    }
};

const exportDataAsCSV = async (data, fileName) => {
    try {
        if (!data || !data.length) {
            console.error("No valid data to save.");
            return;
        }

        const csvWriter = createObjectCsvWriter({
            path: fileName,
            header: Object.keys(data[0]).map(key => ({ id: key, title: key }))
        });

        await csvWriter.writeRecords(data);
        console.log(`Data successfully saved to ${fileName}`);
    } catch (error) {
        console.error(`Error saving data as CSV:`, error);
    }
};

(async () => {
    //gets caught by bot, if more then 1 year. fix if not lazy
    const browsera = await launchBrowser();
    await exportFinalData(browsera, 2025, 2025);
    await browsera.close();
})();
