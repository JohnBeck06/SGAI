import puppeteer from 'puppeteer';
import { createObjectCsvWriter } from 'csv-writer';
import fs from 'fs';

let browser;

const launchBrowser = async () => {
  if (!browser) {
    browser = await puppeteer.launch({
      headless: true, // Changed to true for faster execution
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

// Cache for player URLs to avoid redundant lookups
const playerUrlCache = new Map();

const getPlayerGameLogUrl = async (browser, team, player, year) => {
  const cacheKey = `${team}-${player}-${year}`;
  
  // Check cache first
  if (playerUrlCache.has(cacheKey)) {
    return playerUrlCache.get(cacheKey);
  }
  
  try {
    const page = await browser.newPage();
    
    // Optimize page loading
    await page.setRequestInterception(true);
    page.on('request', (req) => {
      const resourceType = req.resourceType();
      if (resourceType === 'image' || resourceType === 'stylesheet' || resourceType === 'font') {
        req.abort();
      } else {
        req.continue();
      }
    });
    
    const teamURL = `https://www.basketball-reference.com/teams/${team.toUpperCase()}/${year}.html`;
    
    await page.goto(teamURL, { waitUntil: 'domcontentloaded' });

    const playerURL = await page.evaluate((playerName, year) => {
      const players = [...document.querySelectorAll("#roster tbody tr td:nth-child(2) a")];
      const playerElement = players.find(el => el.textContent.trim() === playerName);
      return playerElement ? playerElement.href.replace(".html", `/gamelog/${year}`) : null;
    }, player, year);

    await page.close(); // Close the page after use
    
    // Cache the result
    playerUrlCache.set(cacheKey, playerURL);
    return playerURL;

  } catch (error) {
    console.error("Error in getPlayerGameLogUrl:", error);
    return null;
  }
};

// Load team stats once at the beginning
let teamStatsData = null;
const loadTeamStats = () => {
  if (teamStatsData) return teamStatsData;
  
  const teamStatsPath = './csv-files/team_stats.csv';
  const rawData = fs.readFileSync(teamStatsPath, 'utf-8').split('\n').map(row => row.split(','));
  const headers = rawData[0];
  const teamStatsRows = rawData.slice(1);
  
  // Pre-process team stats for faster lookups
  const processedData = new Map();
  teamStatsRows.forEach(row => {
    const team = row[0].trim();
    const year = parseInt(row[1], 10);
    const key = `${team}-${year}`;
    processedData.set(key, {
      srs: row[2] || "N/A",
      pace: row[3] || "N/A",
      off_rtg: row[4] || "N/A",
      def_rtg: row[5] || "N/A"
    });
  });
  
  teamStatsData = processedData;
  return teamStatsData;
};

const extractStatGenLog = async (page, stat) => {
  return page.evaluate((stat) => {
    return [...document.querySelectorAll(`td[data-stat="${stat}"]`)].map(el => el.textContent.trim());
  }, stat);
};

// Extract multiple stats in a single evaluate call for better performance
const batchExtractStats = async (page, statsList) => {
  return page.evaluate((statsList) => {
    const results = {};
    statsList.forEach(stat => {
      results[stat] = [...document.querySelectorAll(`td[data-stat="${stat}"]`)].map(el => el.textContent.trim());
    });
    return results;
  }, statsList);
};

const processPlayer = async (browser, team, playerName, year) => {
  try {
    const playerURL = await getPlayerGameLogUrl(browser, team, playerName, year);

    if (!playerURL) {
      console.error(`Player ${playerName} not found for year ${year}.`);
      return null;
    }

    const playerAdvUrl = playerURL.replace(`/gamelog/${year}`, `/gamelog-advanced/${year}`);

    // Create pages with optimized settings
    const page = await browser.newPage();
    
    // Optimize page loading
    await page.setRequestInterception(true);
    page.on('request', (req) => {
      const resourceType = req.resourceType();
      if (resourceType === 'image' || resourceType === 'stylesheet' || resourceType === 'font') {
        req.abort();
      } else {
        req.continue();
      }
    });

    await page.goto(playerURL, { waitUntil: 'domcontentloaded' });

    const statsToExtract = [
      "pts", "ast", "trb", "orb", "drb", "stl", "blk", "tov", "pf", "game_score",
      "fga", "fg3a", "fta", "fg_pct", "fg3_pct", "ft_pct",
      "opp_id", "mp", "game_season", "date_game", "game_location"
    ];
    
    // Extract all regular stats in one go
    const regularStatsResults = await batchExtractStats(page, statsToExtract);
    
    await page.goto(playerAdvUrl, { waitUntil: 'domcontentloaded' });

    const advStatsToExtract = [
      "ts_pct", "efg_pct", "orb_pct", "drb_pct", "trb_pct", "ast_pct", 
      "stl_pct", "blk_pct", "tov_pct", "usg_pct", "off_rtg", "def_rtg", 
      "gmsc"
    ];
    
    // Extract all advanced stats in one go
    const advStatsResults = await batchExtractStats(page, advStatsToExtract);

    await page.close();

    // Use pre-loaded team stats
    const teamStats = loadTeamStats();
    const oppTeams = regularStatsResults.opp_id;
    
    // Process opponent stats more efficiently
    const opp_srs = [];
    const opp_pace = [];
    const opp_off_rtg = [];
    const opp_def_rtg = [];

    oppTeams.forEach(oppTeam => {
      const key = `${oppTeam}-${year}`;
      const teamData = teamStats.get(key);
      
      if (teamData) {
        opp_srs.push(teamData.srs);
        opp_pace.push(teamData.pace);
        opp_off_rtg.push(teamData.off_rtg);
        opp_def_rtg.push(teamData.def_rtg);
      } else {
        opp_srs.push("N/A");
        opp_pace.push("N/A");
        opp_off_rtg.push("N/A");
        opp_def_rtg.push("N/A");
        console.warn(`No match found for ${oppTeam} in year ${year}`);
      }
    });

    // Return organized data
    return {
      playerName,
      team, 
      year,
      pts: regularStatsResults.pts,
      ast: regularStatsResults.ast,
      trb: regularStatsResults.trb,
      orb: regularStatsResults.orb,
      drb: regularStatsResults.drb,
      stl: regularStatsResults.stl,
      blk: regularStatsResults.blk,
      tov: regularStatsResults.tov,
      pf: regularStatsResults.pf,
      game_score: regularStatsResults.game_score,
      fga: regularStatsResults.fga,
      fg3a: regularStatsResults.fg3a,
      fta: regularStatsResults.fta,
      fgPct: regularStatsResults.fg_pct,
      fg3Pct: regularStatsResults.fg3_pct,
      ftPct: regularStatsResults.ft_pct,
      opp_teams: regularStatsResults.opp_id,
      minutes_played: regularStatsResults.mp,
      game_numbers: regularStatsResults.game_season,
      game_dates: regularStatsResults.date_game,
      game_locations: regularStatsResults.game_location,
      ts_pct: advStatsResults.ts_pct,
      efg_pct: advStatsResults.efg_pct,
      orb_pct: advStatsResults.orb_pct,
      drb_pct: advStatsResults.drb_pct,
      trb_pct: advStatsResults.trb_pct,
      ast_pct: advStatsResults.ast_pct,
      stl_pct: advStatsResults.stl_pct,
      blk_pct: advStatsResults.blk_pct,
      tov_pct: advStatsResults.tov_pct,
      usg_pct: advStatsResults.usg_pct,
      off_rtg: advStatsResults.off_rtg,
      def_rtg: advStatsResults.def_rtg,
      gmsc: advStatsResults.gmsc,
      opp_srs,
      opp_pace,
      opp_off_rtg,
      opp_def_rtg,
    };

  } catch (error) {
    console.error(`Error processing player ${playerName} for year ${year}:`, error);
    return null;
  }
};

const saveToCSV = async (data) => {
  const filePath = `./csv-files/player_stats.csv`;
  const csvWriter = createObjectCsvWriter({
    path: filePath,
    header: Object.keys(data[0]).map(key => ({ id: key, title: key.toUpperCase() }))
  });
  await csvWriter.writeRecords(data);
  console.log(`Data saved to ${filePath}`);
};

const run = async () => {
  const browser = await launchBrowser();
  
  // Pre-load team stats
  loadTeamStats();

  const team = 'CLE'; 
  const name = 'Jarrett Allen';
  const allResults = [];
  
  // Process multiple years in parallel
  const years = [2024, 2025];
  const promises = years.map(year => processPlayer(browser, team, name, year));
  const results = await Promise.all(promises);
  
  results.forEach(result => {
    if (result) {
      allResults.push(result);
    }
  });
  
  if (allResults.length > 0) {
    const flattenedResults = [];

    allResults.forEach(playerResult => {
      const maxGames = playerResult.game_numbers.length;
  
      for (let gameNumber = 0, statIndex = 0; gameNumber < maxGames; gameNumber++) {
        const gameNum = playerResult.game_numbers[gameNumber];
  
        const baseData = {
          playerName: playerResult.playerName,
          team: playerResult.team,
          year: playerResult.year,
          game_date: playerResult.game_dates?.[gameNumber] || "N/A",
          game_number: gameNum || "N/A"
        };
      
        if (!gameNum) {
          // "DNP" game handling
          flattenedResults.push({
            ...baseData,
            ...Object.fromEntries([
              "pts", "ast", "trb", "orb", "drb", 
              "stl", "blk", "tov", "pf", "game_score",
              "fga", "fg3a", "fta", "fgPct", "fg3Pct", "ftPct",
              "opp_team", "minutes_played", "game_location", "ts_pct", 
              "efg_pct", "orb_pct", "drb_pct", "trb_pct", "ast_pct", 
              "stl_pct", "blk_pct", "tov_pct", "usg_pct", "off_rtg", "def_rtg",
              "opp_srs", "opp_pace", "opp_off_rtg", "opp_def_rtg",
            ].map(stat => [stat, stat === "minutes_played" ? "0" : "DNP"]))
          });
        } else {
          // Normal game data handling
          const statsToExtract = [
            "pts", "ast", "trb", "orb", "drb", 
            "stl", "blk", "tov", "pf", "game_score",
            "fga", "fg3a", "fta", "fgPct", "fg3Pct", "ftPct",
            "opp_teams", "minutes_played", "game_locations", "ts_pct", 
            "efg_pct", "orb_pct", "drb_pct", "trb_pct", "ast_pct", 
            "stl_pct", "blk_pct", "tov_pct", "usg_pct", "off_rtg", "def_rtg", 
            "opp_srs", "opp_pace", "opp_off_rtg", "opp_def_rtg",
          ];

          const extractedStats = Object.fromEntries(
            statsToExtract.map(stat => [
              stat === "opp_teams" ? "opp_team" : stat, 
              playerResult[stat]?.[statIndex] || "N/A"
            ])
          );

          flattenedResults.push({
            ...baseData,
            ...extractedStats,
          });
          
          statIndex++;
        }
      }
    });  

    await saveToCSV(flattenedResults);
  }

  await browser.close();
};

run();