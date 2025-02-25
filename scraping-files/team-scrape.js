
import puppeteer from 'puppeteer';

import fs from 'fs';

let browser;

const launchBrowser = async () => {
  if (!browser) {
    browser = await puppeteer.launch({
      headless: false,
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

const gotoWithRetry = async (page, url, retries = 3, delay = 1000) => {
  for (let i = 0; i < retries; i++) {
    try {
      await page.goto(url, { waitUntil: 'networkidle2', timeout: 10000 });
      if (await page.content()) return;
    } catch (error) {
      console.warn(`Retry ${i + 1} for ${url} failed.`);
      await new Promise(resolve => setTimeout(resolve, delay));
    }
  }
  throw new Error(`Failed to load ${url} after ${retries} retries.`);
};


const createPageWithDelay = async (browser, delay = 1000) => {
  const page = await browser.newPage();
  await new Promise(resolve => setTimeout(resolve, delay));
  return page;
};



const getPlayerGameLogUrl = async (browser, team) => {
  try {
    const page = await browser.newPage();
    await page.setUserAgent('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36');
    await page.setExtraHTTPHeaders({
        'Accept-Language': 'en-US,en;q=0.9',
        'Referer': 'https://www.google.com/'
    });

    const teamURL = `https://www.basketball-reference.com/teams/${team.toUpperCase()}/2025.html`;

    await gotoWithRetry(page, teamURL);
    await page.waitForSelector("#roster tbody tr td:nth-child(2) a", { timeout: 1000 });

    const players = await page.evaluate(() => {
      const playerElements = [...document.querySelectorAll("#roster tbody tr td:nth-child(2) a")];
      return playerElements.map(player => ({
        NAME: player.textContent.trim(),
        URL: player.href.replace(".html", "/gamelog/2025")
      }));
    });

    await page.close();
    return players;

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


const getTeamGameStats = async (browser, team) => {
  try {
      const page = await createPageWithDelay(browser);

      await page.setUserAgent('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36');
      await page.setExtraHTTPHeaders({
          'Accept-Language': 'en-US,en;q=0.9',
          'Referer': 'https://www.google.com/'
      });

      const teamURL = `https://www.basketball-reference.com/teams/${team.toUpperCase()}/2025.html`;

      await gotoWithRetry(page, teamURL);

      // Replace page.waitForTimeout with a standard timeout
      await new Promise(resolve => setTimeout(resolve, 2000)); // 2-second delay

      const stats = await page.evaluate(() => {
          const extractNumber = (text) => parseFloat(text.replace(/[^0-9.-]+/g, "")) || null;

          // Extract team name directly from the page header
          const teamName = document.querySelector("#meta div h1 span")?.textContent?.trim() || "Unknown Team";

          // Locate the correct paragraphs containing SRS, Pace, Off Rtg, Def Rtg, Net Rtg
          const metaElements = [...document.querySelectorAll("#meta > div:nth-child(2) > p")].map(el => el.textContent.trim());
          
          const srsMatch = metaElements.find(el => el.includes("SRS:"))?.match(/SRS: ([\d.-]+)/);
          const paceMatch = metaElements.find(el => el.includes("Pace:"))?.match(/Pace: ([\d.-]+)/);
          const offRtgMatch = metaElements.find(el => el.includes("Off Rtg:"))?.match(/Off Rtg: ([\d.-]+)/);
          const defRtgMatch = metaElements.find(el => el.includes("Def Rtg:"))?.match(/Def Rtg: ([\d.-]+)/);
          const netRtgMatch = metaElements.find(el => el.includes("Net Rtg:"))?.match(/Net Rtg: ([\d.-]+)/);

          return {
              srs: extractNumber(srsMatch?.[1] || ""),
              pace: extractNumber(paceMatch?.[1] || ""),
              off_rtg: extractNumber(offRtgMatch?.[1] || ""),
              def_rtg: extractNumber(defRtgMatch?.[1] || ""),
          };
      });

      console.log(`Stats for ${team}:`, stats); // Log the stats for each team

      await page.close();
      return stats;

  } catch (error) {
      console.error("Error in getTeamGameStats:", error);
      return null;
  }
};



/**
 * Processes player statistics.
 * @param {puppeteer.Browser} browser - Puppeteer browser instance.
 * @param {string} Team - NBA team abbreviation.
 * @param {string} Player - Player's full name.
 */
const processPlayer = async (browser, team) => {
  try {

    let aPlayerStats = []

    const playerList = await getPlayerGameLogUrl(browser, team);

    //change to for each going through everyone one on the roaster 
    // Find the object that contains the player_name key dynamically
    // Use bracket notation to access dynamic key

    for (const playerData of playerList) {
      const player_name = playerData.NAME;
      const player_URL = playerData.URL;

      if (!player_URL) {
        console.error(`Player ${player_name} not found.`);
        return null; // Return null to prevent further errors
      }



      const page = await createPageWithDelay(browser);
      await page.goto(player_URL, { waitUntil: 'domcontentloaded' });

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

      // Attempt to extract all stats safely
      const extractedStats = await Promise.all(
        statsToExtract.map(async (stat) => {
          try {
            return await extractStatGenLog(page, stat) ?? null; // Avoid undefined values
          } catch (error) {
            console.error(`Error extracting ${stat} for ${player_name}:`, error);
            return null;
          }
        })
      );

      // Ensure extractedStats is properly populated
      if (extractedStats.includes(undefined)) {
        console.error(`Failed to extract stats for ${player_name}.`);
        await page.close();
        return null;
      }

      let [
        pts, ast, trb, orb, drb, stl, blk, tov, pf, game_score,
        fga, fg3a, fta, fgPct, fg3Pct, ftPct,
        opp_teams, minutes_played, game_numbers, game_dates, game_locations
      ] = extractedStats;

      // Clean data by filtering out invalid games
      if (!game_numbers || !Array.isArray(game_numbers)) {
        console.error(`Invalid game numbers for ${player_name}`);
        await page.close();
        return null;
      }

      const validIndices = game_numbers.map((num, index) => num !== '' ? index : null).filter(i => i !== null);
      const cleanData = arr => validIndices.map(i => arr[i] ?? null);

      game_numbers = cleanData(game_numbers);
      opp_teams = cleanData(opp_teams);
      game_dates = cleanData(game_dates);
      game_locations = cleanData(game_locations).map(loc => (loc === '@' ? 'Away' : 'Home'));

      await page.goto(player_URL.replace("gamelog", "gamelog-advanced"), { waitUntil: 'domcontentloaded' });

      // Extract advanced stats separately
      const extractedAdvStats = await Promise.all(
        advStatsToExtract.map(async (stat) => {
          try {
            return await extractStatGenLog(page, stat) ?? null;
          } catch (error) {
            console.error(`Error extracting ${stat} for ${player_name}:`, error);
            return null;
          }
        })
      );
      
      let [
        ts_pct, efg_pct, orb_pct, drb_pct, trb_pct, ast_pct, 
        stl_pct, blk_pct, tov_pct, usg_pct, off_rtg, def_rtg, 
        gmsc, bpm
      ] = extractedAdvStats;



      await page.close();

      aPlayerStats.push({
        player_name,
        team,
        pts, ast, trb, orb, drb, stl, blk, tov, pf, game_score,
        fga, fg3a, fta, fgPct, fg3Pct, ftPct,
        opp_teams, minutes_played, game_numbers, game_dates, game_locations,
        usg_pct, off_rtg, ts_pct, efg_pct, orb_pct, drb_pct, trb_pct, ast_pct, 
        stl_pct, blk_pct, tov_pct, def_rtg, 
      });
  }

  return(aPlayerStats);

  } catch (error) {
    console.error(`Error processing player:`, error);
    return null;
  }
};


const getOppTeamStats = async (browser, team, targetPlayer) => {
  const pageA = await createPageWithDelay(browser);

  try {
    let totalTeamPlayerStats = await processPlayer(browser, team);

    let targetPlayerOnlyStats = totalTeamPlayerStats.filter(player => player.player_name === targetPlayer);

    if (!targetPlayerOnlyStats.length) {
      console.error(`No stats found for player ${targetPlayer}`);
      return;
    }

    totalTeamPlayerStats = totalTeamPlayerStats.filter(player => player.player_name !== targetPlayer);

    let targetPlayerOpps = targetPlayerOnlyStats[0].opp_teams;

    // Initialize arrays for each stat
    let aggregatedStats = {
      opp_srs: [],
      opp_pace: [],
      opp_off_rtg: [],
      opp_def_rtg: []
    };

    for (let i = 0; i < targetPlayerOpps.length; i++) {
      try {
        const teamStats = await getTeamGameStats(browser, targetPlayerOpps[i]);

        if (teamStats) {
          // Push each stat into its respective array
          aggregatedStats.opp_srs.push(teamStats.srs?.toString() ?? "null");
          aggregatedStats.opp_pace.push(teamStats.pace?.toString() ?? "null");
          aggregatedStats.opp_off_rtg.push(teamStats.off_rtg?.toString() ?? "null");
          aggregatedStats.opp_def_rtg.push(teamStats.def_rtg?.toString() ?? "null");
        } else {
          console.warn(`No stats found for opponent ${targetPlayerOpps[i]}`);
        }

      } catch (error) {
        console.error(`Error fetching stats for opponent ${targetPlayerOpps[i]}:`, error);
      }
    }

    // Assign the aggregated stats to the target player's data
    targetPlayerOnlyStats[0].opp_team_stats = aggregatedStats;

    const combinedStats = [
      { team_stats: totalTeamPlayerStats },
      { target_player_stats: targetPlayerOnlyStats[0] }
    ];

    console.log("Combined Stats:", combinedStats);

    return combinedStats;

  } catch (error) {
    console.error("Error in getOppTeamStats:", error);
  } finally {
    await pageA.close();
  }
};


/**
 * Saves the team data as a JSON file.
 * @param {Object} data - The team data to save.
 * @param {string} fileName - The file name for the JSON file.
 *//**
 * Saves the team data as a JSON file.
 * @param {Object} data - The data to save.
 * @param {string} fileName - The file name for the JSON file.
 */
const saveDataAsJSON = (data, fileName) => {
  try {
    fs.writeFileSync(fileName, JSON.stringify(data, null, 2), 'utf8');
    console.log(`Data successfully saved to ${fileName}`);
  } catch (error) {
    console.error(`Error saving data as JSON:`, error);
  }
};

const exportFinalData = async (browser, team, targetPlayer) => {
  try {
    const finalData = await getOppTeamStats(browser, team, targetPlayer);

    if (!finalData) {
      console.error("No data to save.");
      return;
    }

    // Destructure the finalData into team and target player data
    const [teamStats, targetPlayerStats] = finalData;

    // File paths
    const teamFileName = `./json-files/${team}_team_stats.json`;
    const playerFileName = `./json-files/${targetPlayerStats.target_player_stats.player_name.replace(/\s+/g, '_')}_stats.json`;

    // Save data into separate files
    saveDataAsJSON(teamStats.team_stats, teamFileName);
    saveDataAsJSON(targetPlayerStats.target_player_stats, playerFileName);

  } catch (error) {
    console.error("Error exporting final data:", error);
  }
};

const browsera = await launchBrowser();

await exportFinalData(browsera, "LAL", "LeBron James");

await browser.close();