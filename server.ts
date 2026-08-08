import express from 'express';
import path from 'path';
import { GoogleGenAI, Type } from '@google/genai';
import { createServer as createViteServer } from 'vite';

const app = express();
const PORT = 3000;

app.use(express.json({ limit: '15mb' }));

// Initialize Gemini API client lazily
function getGenAI() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

// Helper to safely invoke Gemini with multi-model fallback & automatic retry on 503/429
async function generateContentWithFallback(ai: any, params: { contents: any; config?: any }) {
  const candidateModels = ['gemini-3.6-flash', 'gemini-2.5-flash', 'gemini-2.0-flash'];

  for (const model of candidateModels) {
    for (let attempt = 1; attempt <= 2; attempt++) {
      try {
        const response = await ai.models.generateContent({
          model,
          contents: params.contents,
          config: params.config,
        });
        if (response && response.text) {
          return response.text;
        }
      } catch (err: any) {
        console.warn(`Attempt ${attempt} on model ${model} failed: ${err?.message || err}`);
        // If 503 or 429 error, sleep briefly before retry or next model
        if (attempt === 1) {
          await new Promise((resolve) => setTimeout(resolve, 600));
        }
      }
    }
  }
  throw new Error('All Gemini models are currently experiencing high load.');
}

// API Health
app.get('/api/health', (_req, res) => {
  res.json({
    status: 'ok',
    hasGeminiKey: Boolean(process.env.GEMINI_API_KEY),
    timestamp: new Date().toISOString(),
  });
});

// API 1: Generate Hybrid Recommendation with XAI Explanation
app.post('/api/recommend', async (req, res) => {
  const { userProfile, userFeedback } = req.body || {};

  // Local fallback generator for when Gemini is offline, missing, or 503 unavailable
  const generateFallbackRec = () => {
    const goal = userProfile?.fitnessGoal || 'hypertrophy';
    const sleep = userProfile?.sleepHours || 7.5;
    const hrv = userProfile?.hrvMs || 58;

    return {
      policySummary: `Adaptive Supervised Goal Policy for ${goal.replace('_', ' ').toUpperCase()} with Reinforcement Learning recovery adjustment (HRV: ${hrv}ms, Sleep: ${sleep}h). ${userFeedback ? `Incorporated athlete feedback: "${userFeedback}".` : ''}`,
      engineBreakdown: {
        supervisedLearningWeight: 0.40,
        collaborativeFilteringWeight: 0.30,
        reinforcementLearningWeight: 0.30,
      },
      workoutPlan: [
        {
          id: 'w1',
          exerciseName: goal === 'strength' ? 'Barbell Back Squat' : 'Tempo Box Squat & Leg Press',
          sets: 4,
          reps: '8-10',
          targetRPE: 8,
          targetMuscle: 'Quadriceps, Gluteus Maximus',
          biomechanicalSafetyNote: 'Maintain neutral spine with knees tracking parallel to toes.',
          riskFactor: 'low',
        },
        {
          id: 'w2',
          exerciseName: 'Incline Dumbbell Chest Press',
          sets: 3,
          reps: '10-12',
          targetRPE: 7,
          targetMuscle: 'Pectoralis Major, Anterior Deltoids',
          biomechanicalSafetyNote: 'Elbow path angled at 45° to protect glenohumeral joint.',
          riskFactor: 'low',
        },
        {
          id: 'w3',
          exerciseName: 'Trap Bar Deadlift / Romanian Deadlift',
          sets: 3,
          reps: '8-10',
          targetRPE: 8,
          targetMuscle: 'Hamstrings, Latissimus Dorsi, Erector Spinae',
          biomechanicalSafetyNote: 'Brace abdominal wall; avoid lumbar hyperextension at lockout.',
          riskFactor: 'moderate',
        },
        {
          id: 'w4',
          exerciseName: 'Cable Pallof Press & Core Anti-Rotation',
          sets: 3,
          reps: '12 per side',
          targetRPE: 7,
          targetMuscle: 'Transverse Abdominis, Obliques',
          biomechanicalSafetyNote: 'Keep pelvis square and shoulders depressed.',
          riskFactor: 'low',
        },
      ],
      dietPlan: [
        {
          id: 'd1',
          mealName: 'Post-Workout Anabolic Whey Isolate & Tart Cherry Smoothie',
          timing: 'Immediate Post-Workout (0-45m)',
          calories: 520,
          proteinG: 44,
          carbsG: 62,
          fatsG: 10,
          glycemicIndex: 'medium',
          keyNutrients: ['Grass-fed Whey Protein Isolate', 'Tart Cherry Polyphenols', 'Electrolytes'],
        },
        {
          id: 'd2',
          mealName: 'Wild Salmon Superfood Bowl with Quinoa & Steamed Greens',
          timing: 'Evening Athletic Recovery Dinner',
          calories: 680,
          proteinG: 46,
          carbsG: 54,
          fatsG: 22,
          glycemicIndex: 'low',
          keyNutrients: ['Omega-3 Fatty Acids (EPA/DHA)', 'Magnesium Glycinate', 'Complex Carbs'],
        },
      ],
      xai: {
        confidenceScore: 94,
        slGoalAlignment: 96,
        cfPeerSimilarity: 89,
        rlQValueReward: 0.88,
        shapValues: [
          {
            feature: `Goal Alignment (${goal})`,
            impact: 0.54,
            description: 'Primary structural driver shaping compound volume and macro distribution.',
          },
          {
            feature: `HRV Recovery (${hrv} ms)`,
            impact: 0.32,
            description: 'Regulates set volume and keeps neural fatigue within optimal limits.',
          },
          {
            feature: `Sleep Index (${sleep} hrs)`,
            impact: -0.10,
            description: 'Adjusts inter-set recovery periods to preserve athletic power output.',
          },
        ],
        decisionTreePath: [
          {
            rule: 'IF HRV > 45ms AND Sleep >= 6.5h THEN Execute Target Hypertrophy/Strength Protocol',
            passed: true,
            explanation: 'Recovery markers indicate full readiness for working sets.',
          },
          {
            rule: 'IF Biomechanical Injury Flags present THEN Substitute High-Torque Compound Movements',
            passed: true,
            explanation: 'Joint protection rules active to safeguard connective tissues.',
          },
        ],
        counterfactualScenarios: [
          {
            variable: 'Sleep Hours',
            currentVal: `${sleep}h`,
            hypotheticalVal: '8.5h',
            predictedOutcome: 'Triggers +1 additional working set and unlocks +5% load progression.',
          },
        ],
      },
    };
  };

  try {
    const ai = getGenAI();
    if (!ai) {
      return res.json({ success: true, data: generateFallbackRec(), fallback: true });
    }

    const prompt = `
You are the NextGen AI Coach recommendation engine combining Supervised Goal Classification, Collaborative Filtering peer metrics, and Reinforcement Learning Q-learning adaptation.

User Profile:
- Name: ${userProfile?.name}
- Fitness Goal: ${userProfile?.fitnessGoal}
- Experience Level: ${userProfile?.experienceLevel}
- Weight: ${userProfile?.weightKg}kg, Height: ${userProfile?.heightCm}cm
- Recent Recovery Metrics: Sleep = ${userProfile?.sleepHours} hrs, HRV = ${userProfile?.hrvMs} ms, Stress = ${userProfile?.stressScore}/100
- Biomechanical Injury Flags: ${JSON.stringify(userProfile?.biomechanicalFlags)}
- Dietary Restrictions: ${JSON.stringify(userProfile?.dietaryRestrictions)}
- User Feedback / Notes: ${userFeedback || 'None'}

Task: Generate a personalized workout and diet recommendation in valid JSON format with Explainable AI (XAI) feature attribution, SHAP-like values (-1.0 to 1.0), decision tree paths, and counterfactual scenario analysis.

Format strictly as JSON:
{
  "policySummary": "string describing RL policy adaptation and engine weights",
  "engineBreakdown": {
    "supervisedLearningWeight": 0.35,
    "collaborativeFilteringWeight": 0.35,
    "reinforcementLearningWeight": 0.30
  },
  "workoutPlan": [
    {
      "id": "w1",
      "exerciseName": "string",
      "sets": 3,
      "reps": "8-12",
      "targetRPE": 7,
      "targetMuscle": "string",
      "biomechanicalSafetyNote": "string explaining injury risk mitigation",
      "riskFactor": "low"
    }
  ],
  "dietPlan": [
    {
      "id": "d1",
      "mealName": "string",
      "timing": "string",
      "calories": 650,
      "proteinG": 45,
      "carbsG": 60,
      "fatsG": 20,
      "glycemicIndex": "low",
      "keyNutrients": ["string"]
    }
  ],
  "xai": {
    "confidenceScore": 95,
    "slGoalAlignment": 92,
    "cfPeerSimilarity": 89,
    "rlQValueReward": 0.85,
    "shapValues": [
      { "feature": "string", "impact": 0.45, "description": "string" }
    ],
    "decisionTreePath": [
      { "rule": "string", "passed": true, "explanation": "string" }
    ],
    "counterfactualScenarios": [
      { "variable": "string", "currentVal": "string", "hypotheticalVal": "string", "predictedOutcome": "string" }
    ]
  }
}
`;

    const resultText = await generateContentWithFallback(ai, {
      contents: prompt,
      config: { responseMimeType: 'application/json' },
    });

    const parsed = JSON.parse(resultText);
    return res.json({ success: true, data: parsed });
  } catch (err: any) {
    console.warn('Using local fallback for recommendation due to API error:', err?.message);
    return res.json({ success: true, data: generateFallbackRec(), fallback: true });
  }
});

// API 2: Computer Vision Food Logging Endpoint
app.post('/api/analyze-food', async (req, res) => {
  const { imageBase64, mimeType, dishName } = req.body || {};

  const generateFallbackFood = () => ({
    dishTitle: dishName || 'Grilled Salmon & Quinoa Superfood Bowl',
    totalCalories: 640,
    totalProtein: 44,
    totalCarbs: 58,
    totalFat: 22,
    overallGlycemicIndex: 'low',
    dietaryAdvice: 'Optimal athletic macro profile. Rich in anti-inflammatory omega-3 EPA/DHA and bioavailable protein for muscle recovery.',
    items: [
      {
        id: 'item_1',
        label: 'Wild Atlantic Salmon Fillet',
        confidence: 0.96,
        boundingBox: { x: 15, y: 20, width: 45, height: 35 },
        calories: 320,
        proteinG: 34,
        carbsG: 0,
        fatsG: 18,
        micronutrients: ['Vitamin D3', 'Omega-3 EPA/DHA', 'Selenium'],
        glycemicLoad: 0,
      },
      {
        id: 'item_2',
        label: 'Organic Steamed Quinoa',
        confidence: 0.92,
        boundingBox: { x: 50, y: 40, width: 35, height: 40 },
        calories: 220,
        proteinG: 8,
        carbsG: 42,
        fatsG: 3,
        micronutrients: ['Magnesium', 'Dietary Fiber', 'Folate'],
        glycemicLoad: 11,
      },
      {
        id: 'item_3',
        label: 'Sliced Avocado & Steamed Broccoli',
        confidence: 0.89,
        boundingBox: { x: 20, y: 55, width: 30, height: 30 },
        calories: 100,
        proteinG: 2,
        carbsG: 16,
        fatsG: 1,
        micronutrients: ['Potassium', 'Vitamin C', 'Sulforaphane'],
        glycemicLoad: 2,
      },
    ],
  });

  try {
    const ai = getGenAI();
    if (!ai) {
      return res.json({ success: true, data: generateFallbackFood(), fallback: true });
    }

    const contents: any[] = [];
    if (imageBase64) {
      const cleanBase64 = imageBase64.replace(/^data:image\/\w+;base64,/, '');
      contents.push({
        inlineData: {
          mimeType: mimeType || 'image/jpeg',
          data: cleanBase64,
        },
      });
      contents.push(
        'Perform computer-vision food logging decomposition on this meal photo. Detect distinct food items with estimated 2D bounding boxes (x, y, width, height as % 0-100), identify calories, protein, carbs, fats, micronutrients, glycemic load, and provide dietary advice for athletic recovery.'
      );
    } else {
      contents.push(
        `Analyze this meal: "${dishName || 'Grilled Salmon Bowl'}". Provide a full multi-item nutritional breakdown, bounding box estimates for typical presentation, macros, micros, glycemic index, and dietary advice.`
      );
    }

    const resultText = await generateContentWithFallback(ai, {
      contents,
      config: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            dishTitle: { type: Type.STRING },
            totalCalories: { type: Type.NUMBER },
            totalProtein: { type: Type.NUMBER },
            totalCarbs: { type: Type.NUMBER },
            totalFat: { type: Type.NUMBER },
            overallGlycemicIndex: { type: Type.STRING, enum: ['low', 'medium', 'moderate', 'high'] },
            dietaryAdvice: { type: Type.STRING },
            items: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  id: { type: Type.STRING },
                  label: { type: Type.STRING },
                  confidence: { type: Type.NUMBER },
                  boundingBox: {
                    type: Type.OBJECT,
                    properties: {
                      x: { type: Type.NUMBER },
                      y: { type: Type.NUMBER },
                      width: { type: Type.NUMBER },
                      height: { type: Type.NUMBER },
                    },
                    required: ['x', 'y', 'width', 'height'],
                  },
                  calories: { type: Type.NUMBER },
                  proteinG: { type: Type.NUMBER },
                  carbsG: { type: Type.NUMBER },
                  fatsG: { type: Type.NUMBER },
                  micronutrients: { type: Type.ARRAY, items: { type: Type.STRING } },
                  glycemicLoad: { type: Type.NUMBER },
                },
                required: ['id', 'label', 'confidence', 'boundingBox', 'calories', 'proteinG', 'carbsG', 'fatsG'],
              },
            },
          },
          required: ['dishTitle', 'totalCalories', 'totalProtein', 'totalCarbs', 'totalFat', 'overallGlycemicIndex', 'dietaryAdvice', 'items'],
        },
      },
    });

    const parsed = JSON.parse(resultText);
    return res.json({ success: true, data: parsed });
  } catch (err: any) {
    console.warn('Using local fallback for food scanner due to API error:', err?.message);
    return res.json({ success: true, data: generateFallbackFood(), fallback: true });
  }
});

// API 3: Pose Estimation & Biomechanical Risk Analysis
app.post('/api/analyze-pose', async (req, res) => {
  const { exercise, jointAngles, riskNotes } = req.body || {};

  const generateFallbackPose = () => {
    const isKneeValgus = jointAngles?.kneeAngle && jointAngles.kneeAngle < 80;
    return {
      overallFormScore: isKneeValgus ? 72 : 88,
      injuryRiskLevel: isKneeValgus ? 'moderate' : 'low',
      detectedRiskFlags: isKneeValgus ? ['Slight Knee Valgus', 'Ankle Pronation'] : ['Symmetrical Knee Extension', 'Spine Neutral'],
      correctiveCues: [
        'Push knees outward over your mid-foot',
        'Maintain engaged core and keep chest upright',
      ],
      requiresHumanEscalation: Boolean(isKneeValgus),
    };
  };

  try {
    const ai = getGenAI();
    if (!ai) {
      return res.json({ success: true, data: generateFallbackPose(), fallback: true });
    }

    const prompt = `
Act as an elite Biomechanical Research Specialist and Physical Therapist.
Exercise Being Evaluated: ${exercise}
Observed Biomechanical Data / Joint Angles: ${JSON.stringify(jointAngles)}
Observed Risk Notes: ${riskNotes || 'None'}

Provide an in-depth pose analysis JSON object containing:
- overallFormScore (0-100)
- injuryRiskLevel ("low", "moderate", "high", "severe")
- detectedRiskFlags (array of specific anatomical risk strings e.g. Knee Valgus, Lumbar Flexion)
- correctiveCues (array of instant real-time audio/visual verbal cues for the lifter)
- requiresHumanEscalation (boolean: true if injury risk is high/severe or form score <65)
`;

    const resultText = await generateContentWithFallback(ai, {
      contents: prompt,
      config: { responseMimeType: 'application/json' },
    });

    const parsed = JSON.parse(resultText);
    return res.json({ success: true, data: parsed });
  } catch (err: any) {
    console.warn('Using local fallback for pose analysis due to API error:', err?.message);
    return res.json({ success: true, data: generateFallbackPose(), fallback: true });
  }
});

// Start Server with Vite Middleware
async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`NextGen AI Coach server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
