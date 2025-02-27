
import puppeteer from 'puppeteer';

import { createObjectCsvWriter } from 'csv-writer';

let browser;

const launchBrowser = async () => {
  if (!browser) {
    browser = await puppeteer.launch({
      headless: false, // Set to true for headless mode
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

const getPlayerGameLogUrl = async (browser, team, player, year) => {
    try {
      const page = await browser.newPage();
      const teamURL = `https://www.basketball-reference.com/teams/${team.toUpperCase()}/${year}.html`;
  
      await page.goto(teamURL, { waitUntil: 'domcontentloaded' });
  
      const playerURL = await page.evaluate((playerName, year) => {
        const players = [...document.querySelectorAll("#roster tbody tr td:nth-child(2) a")];
        const playerElement = players.find(el => el.textContent.trim() === playerName);
        return playerElement ? playerElement.href.replace(".html", `/gamelog/${year}`) : null;
      }, player, year);
  
      await page.close(); // Close the page after use
      return playerURL;
  
    } catch (error) {
      console.error("Error in getPlayerGameLogUrl:", error);
      return null;
    }
  };

const extractStatGenLog = async (page, stat) => {
    return page.evaluate((stat) => {
      return [...document.querySelectorAll(`td[data-stat="${stat}"]`)].map(el => el.textContent.trim());
    }, stat);
};


const processPlayer = async (browser, team, playerName, year) => {
  try {
      const playerURL = await getPlayerGameLogUrl(browser, team, playerName, year);

      if (!playerURL) {
          console.error(`Player ${playerName} not found for year ${year}.`);
          return null;
      }

      const playerAdvUrl = playerURL.replace(`/gamelog/${year}`, `/gamelog-advanced/${year}`);

      const page = await browser.newPage();
      await page.goto(playerURL, { waitUntil: 'networkidle2' });

      const statsToExtract = [
          "pts", "ast", "trb", "orb", "drb", "stl", "blk", "tov", "pf", "game_score",
          "fga", "fg3a", "fta", "fg_pct", "fg3_pct", "ft_pct",
          "opp_id", "mp", "game_season", "date_game", "game_location"
      ];

      const advStatsToExtract = [
          "ts_pct", "efg_pct", "orb_pct", "drb_pct", "trb_pct", "ast_pct", 
          "stl_pct", "blk_pct", "tov_pct", "usg_pct", "off_rtg", "def_rtg", 
          "gmsc", "bpm"
      ];

      const extractedStats = await Promise.all(
          statsToExtract.map(stat => extractStatGenLog(page, stat))
      );

      // Navigate to the advanced stats page using the same page instance
      await page.goto(playerAdvUrl, { waitUntil: 'networkidle2' });

      const extractedAdvStats = await Promise.all(
          advStatsToExtract.map(stat => extractStatGenLog(page, stat))
      );

      await page.close();

      const [pts, ast, trb, orb, drb, stl, blk, tov, pf, game_score,
          fga, fg3a, fta, fgPct, fg3Pct, ftPct,
          opp_teams, minutes_played, game_numbers, game_dates, game_locations] = extractedStats;

      const [
          ts_pct, efg_pct, orb_pct, drb_pct, trb_pct, ast_pct, 
          stl_pct, blk_pct, tov_pct, usg_pct, off_rtg, def_rtg, bpm
      ] = extractedAdvStats;

      return {
          playerName,
          team,
          pts, ast, trb, orb, drb, stl, blk, tov, pf, game_score,
          fga, fg3a, fta, fgPct, fg3Pct, ftPct,
          opp_teams, minutes_played, game_numbers, game_dates, game_locations,
          usg_pct, off_rtg, ts_pct, efg_pct, orb_pct, drb_pct, trb_pct, ast_pct, 
          stl_pct, blk_pct, tov_pct, def_rtg, bpm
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

  const team = 'ATL'; 
  const name = 'Trae Young';
  const allResults = [];
  
  for (let i = 2020; i <= 2025; i++) {
      const result = await processPlayer(browser, team, name, i);
      if (result) {
          allResults.push(result);
      }
  }

  
  if (allResults.length > 0) {

    const flattenedResults = [];

    //maybe get rid of dnp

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
                      "stl_pct", "blk_pct", "tov_pct", "usg_pct", "off_rtg", "def_rtg", "bpm"
                  ].map(stat => [stat, stat === "minutes_played" ? "0" : "DNP"]))
              });
          } else {
              // Normal game data handling with a loop
              const statsToExtract = [
                  "pts", "ast", "trb", "orb", "drb", 
                  "stl", "blk", "tov", "pf", "game_score",
                  "fga", "fg3a", "fta", "fgPct", "fg3Pct", "ftPct",
                  "opp_teams", "minutes_played", "game_locations", "ts_pct", 
                  "efg_pct", "orb_pct", "drb_pct", "trb_pct", "ast_pct", 
                  "stl_pct", "blk_pct", "tov_pct", "usg_pct", "off_rtg", "def_rtg", 
                  "gmsc", "bpm"
              ];
  
              const extractedStats = Object.fromEntries(
                  statsToExtract.map(stat => [
                      stat === "opp_teams" ? "opp_team" : stat, 
                      playerResult[stat]?.[statIndex] || "N/A"
                  ])
              );
  
              flattenedResults.push({
                  ...baseData,
                  ...extractedStats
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