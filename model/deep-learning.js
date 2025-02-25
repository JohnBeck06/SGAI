import * as tf from '@tensorflow/tfjs-node';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

// Simulate __dirname for ES modules
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Corrected file path to the json-files folder in the PROP-BOT root directory
const filePath = path.resolve(__dirname, '../json-files/CHO_player_stats.json');

// Read and parse the JSON file
const readJsonData = () => {
    try {
        const data = fs.readFileSync(filePath, 'utf8');
        const jsonData = JSON.parse(data);
        return jsonData;
    } catch (error) {
        console.error('Error reading the JSON file:', error);
        return null;
    }
};

const teamData = readJsonData();

// Function to extract a player's stats from the team data
const targetPlayer = (playerName) => {
    if (teamData) {
        return teamData.filter(player => player.player_name === playerName);
    }
    return [];
};

// Prepare training data from JSON
const playerData = targetPlayer('Jusuf Nurkić');

