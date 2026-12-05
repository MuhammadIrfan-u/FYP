import type React from 'react';
import { ArrowLeftRight, BrickWall, Cone, Crosshair, Repeat, Timer, Triangle } from 'lucide-react';
import type { PageId } from '@/types/football';

export type DrillGroup = 'passing' | 'cone';

export interface DrillGuide {
  page: PageId;
  group: DrillGroup;
  title: string;
  badge: string; // players
  icon: React.ElementType;
  summary: string;
  equipment: string[];
  setup: string[]; // how to set up and perform the drill
  filming: string[]; // how to record it so the app can read it
  measures: string[]; // what the report shows
}

const COMMON_FILMING = [
  'Phone on a tripod or leaning against something: the camera must not move.',
  'Film in landscape, in daylight, from the side so everyone is in frame the whole time.',
  'Keep the ball visible: avoid long grass hiding it and people walking through the shot.',
];

export const DRILL_GROUPS: Record<DrillGroup, { title: string; page: PageId; intro: string }> = {
  passing: {
    title: 'Passing Drills',
    page: 'drills_passing',
    intro:
      'Drills where the ball is passed between players or against a wall. Upload a video and the app counts every pass, times it and rates each player.',
  },
  cone: {
    title: 'Cone Drills',
    page: 'drills_cone',
    intro:
      'Drills with a ball and one or two cones. The app finds cones by their colour, so use brightly coloured cones or flat disc markers (orange, yellow, red, lime or blue).',
  },
};

export const DRILLS: DrillGuide[] = [
  {
    page: 'drill_two_player',
    group: 'passing',
    title: '2-Player Passing',
    badge: '2P',
    icon: ArrowLeftRight,
    summary: 'Two players pass the ball back and forth. Passes are counted left ⇄ right.',
    equipment: ['1 ball', '2 players'],
    setup: [
      'Stand 5–15 m apart, one on the LEFT and one on the RIGHT of the camera view.',
      'Pass along the ground to each other; control the ball, then pass back.',
      'Keep going for 30 s – 2 min. Stay roughly in your spot.',
    ],
    filming: COMMON_FILMING,
    measures: ['Passes per player', 'Ball travel time between players', 'Tempo and rhythm', 'Position stability', 'Player rating'],
  },
  {
    page: 'drill_triangle',
    group: 'passing',
    title: '3-Player Triangle',
    badge: '3P',
    icon: Triangle,
    summary: 'Three players in a triangle. The middle (furthest) player is F, the others L and R.',
    equipment: ['1 ball', '3 players'],
    setup: [
      'Make a triangle: one player LEFT, one RIGHT (near the camera) and one in the MIDDLE further away.',
      'Pass around the triangle in any order (e.g. L → F → R → F → L).',
      'Pass along the ground so the ball stays visible.',
    ],
    filming: COMMON_FILMING,
    measures: ['Passes per route (L→F, F→R…)', 'Ball travel time', 'Balance between players', 'Heatmaps', 'Player ratings'],
  },
  {
    page: 'drill_wall',
    group: 'passing',
    title: 'Wall Passing',
    badge: '1P',
    icon: BrickWall,
    summary: 'One player passes against a wall and controls the return.',
    equipment: ['1 ball', 'A flat wall', '1 player'],
    setup: [
      'Stand 2–6 m from a wall.',
      'Pass the ball against the wall, control the rebound, pass again.',
      'A ball that does not come back within 4 s counts as a miss.',
    ],
    filming: [
      'Film from the side so both the player and the wall are in view.',
      ...COMMON_FILMING.slice(0, 1),
    ],
    measures: ['Reps and misses', 'Round-trip time', 'First-touch time', 'Best streak', 'Rating'],
  },
  {
    page: 'drill_cone_circuit',
    group: 'cone',
    title: '2-Cone Roundabout',
    badge: '1P',
    icon: Repeat,
    summary: 'Dribble round the outside of two cones, one after the other (a figure of 8 or an oval). 8 laps.',
    equipment: ['2 cones (tall or flat disc, same colour)', '1 ball', '1 player'],
    setup: [
      'Put the two cones side by side, 3–6 m apart, across the camera view.',
      'Start next to the left (or right) cone with the ball.',
      'Dribble round the outside of the far cone.',
      'Come back and go round the outside of the first cone. That is one lap.',
      'Repeat 8 times without stopping. A figure of 8 or an oval both count.',
    ],
    filming: [
      'Both cones must be visible at the start of the video.',
      'Film from the front so the cones are left and right in the picture, with space around both.',
      ...COMMON_FILMING.slice(0, 1),
    ],
    measures: ['Laps out of 8', 'Lap time (each half)', 'Fatigue (later laps slower?)', 'Consistency', 'Ball control', 'Rating'],
  },
  {
    page: 'drill_cone_shuttle',
    group: 'cone',
    title: 'Cone Shuttle Sprint',
    badge: '1P',
    icon: Timer,
    summary: 'Sprint to the cone with the ball, turn, sprint back. Measures speed and fatigue.',
    equipment: ['1 cone', '1 ball', '1 player'],
    setup: [
      'Place the cone 10–20 m from your start spot.',
      'Stand still at the start spot for a second at the beginning.',
      'Dribble as fast as you can to the cone, turn at it, dribble back to the start.',
      'Repeat 8 times with as little rest as you can.',
    ],
    filming: [
      'The cone must be fully visible at the start of the video.',
      'Film from the side so the whole run is in view.',
      ...COMMON_FILMING.slice(0, 1),
    ],
    measures: ['Time to reach the cone', 'Turn time at the cone', 'Time back', 'Ball control while running', 'Fatigue', 'Rating'],
  },
  {
    page: 'drill_cone_target',
    group: 'cone',
    title: 'Pass at the Cone',
    badge: '1P',
    icon: Crosshair,
    summary: 'Pass the ball at the cone from a distance. Hits, misses and how close each miss was.',
    equipment: ['1 cone', '1 ball (more makes it quicker)', '1 player'],
    setup: [
      'Place the cone 5–15 m away from where you pass.',
      'Pass the ball along the ground and try to hit the cone.',
      'Fetch the ball (or use a new one), go back to your spot and pass again.',
    ],
    filming: [
      'The cone must be fully visible at the start of the video.',
      'Film from the side so the passer, the cone and the space around it are in view.',
      ...COMMON_FILMING.slice(0, 1),
    ],
    measures: ['Hits and misses', 'Accuracy %', 'How far misses went (m) and to which side', 'Pass speed', 'Best streak', 'Rating'],
  },
];

export const drillByPage = (page: PageId) => DRILLS.find((d) => d.page === page);

export const DRILL_PAGES: PageId[] = [
  'drills_passing',
  'drills_cone',
  ...DRILLS.map((d) => d.page),
];

export const coneIcon = Cone;
