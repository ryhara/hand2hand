// Links between the viewer's model adapters (../js/models) and hand2hand.convert.
// One entry per model that can be converted, keyed by the viewer adapter id.
//
//   python: model name for hand2hand.convert
//   variants: viewer variant key -> what it is for hand2hand.convert (only these variants
//       are offered): { part: "hand", side: "left" | "right" } or
//       { part: "body", options?: { gender } } (options are passed to the Python model)
//   methodLabels: optional; names in the menu for the conversion methods of this model
//   setMethod(instance, method, source): optional; prepares the instance to receive the
//       result of `method` from `source` ({ model, options } of the Python model). Resolves
//       to true when the parameters of the instance changed (the panel is then rebuilt)
//   options(params, instance): optional; further options for loading the Python model, taken from
//       the viewer's current parameters
//   toPython(params) -> arguments of the Python model's forward (plain arrays)
//   fromPython(params, result): write converted arguments (batch of one) into the
//       viewer instance's params
//       The viewer's models have no translation parameter, so a converted translation
//       is kept in params.transl and sent back by toPython: conversion and evaluation
//       then see the model where it was placed (the page also draws bodies there).
//   clearSurface(params, part): optional; reset the parameters that are only fitted when
//       the surface is matched (called when that option is turned off)
const HANDS = { left: { part: "hand", side: "left" }, right: { part: "hand", side: "right" } };

function bodies(...genders) {
  return Object.fromEntries(genders.map((gender) => [gender, { part: "body", options: { gender } }]));
}

/** Converted arguments of a model of the SMPL family -> the viewer's params. */
function bodyFromPython(p, result) {
  p.betas.set(result.betas[0].slice(0, p.betas.length));
  p.bodyPose.set(result.body_pose[0]);
  p.globalOrient.set(result.global_orient[0]);
  p.transl = result.transl[0];
  if (p.leftHandPose && result.left_hand_pose) p.leftHandPose.set(result.left_hand_pose[0]);
  if (p.rightHandPose && result.right_hand_pose) p.rightHandPose.set(result.right_hand_pose[0]);
}

export const BRIDGES = {
  mano: {
    python: "mano",
    variants: HANDS,
    toPython(p) {
      const pca = p.poseMode !== "full";
      return {
        betas: Array.from(p.betas),
        hand_pose: pca ? Array.from(p.pca.subarray(0, p.numPca)) : Array.from(p.handPose),
        use_pca: pca,
        flat_hand_mean: p.flatHandMean,
        global_orient: Array.from(p.globalOrient),
        transl: p.transl ?? [0, 0, 0],
      };
    },
    fromPython(p, result) {
      p.betas.set(result.betas[0].slice(0, p.betas.length));
      p.poseMode = "full";
      p.flatHandMean = Boolean(result.flat_hand_mean);
      p.handPose.set(result.hand_pose[0]);
      p.globalOrient.set(result.global_orient[0]);
      p.transl = result.transl[0];
    },
  },
  piano: {
    python: "piano",
    variants: HANDS,
    toPython(p) {
      return {
        betas: Array.from(p.betas),
        hand_pose: Array.from(p.handPose),
        global_orient: Array.from(p.globalOrient),
        transl: p.transl ?? [0, 0, 0],
      };
    },
    fromPython(p, result) {
      p.betas.fill(0);
      p.betas.set(result.betas[0].slice(0, p.betas.length));
      p.handPose.set(result.hand_pose[0]);
      p.globalOrient.set(result.global_orient[0]);
      p.transl = result.transl[0];
    },
  },
  uhm: {
    python: "uhm",
    variants: HANDS,
    toPython(p) {
      return {
        id_code: Array.from(p.idCode),
        hand_pose: Array.from(p.handPose),
        global_orient: Array.from(p.globalOrient),
        transl: p.transl ?? [0, 0, 0],
      };
    },
    fromPython(p, result) {
      p.idCode.set(result.id_code[0]);
      p.handPose.set(result.hand_pose[0]);
      p.globalOrient.set(result.global_orient[0]);
      p.transl = result.transl[0];
    },
  },
  nimble: {
    python: "nimble",
    variants: HANDS,
    toPython(p) {
      const pca = p.poseMode !== "full";
      return {
        betas: Array.from(p.betas),
        hand_pose: pca ? Array.from(p.pca.subarray(0, p.numPca)) : Array.from(p.handPose),
        use_pca: pca,
        flat_hand_mean: p.flatHandMean,
        global_orient: Array.from(p.globalOrient),
        transl: p.transl ?? [0, 0, 0],
      };
    },
    fromPython(p, result) {
      p.betas.set(result.betas[0].slice(0, p.betas.length));
      p.poseMode = "full";
      p.flatHandMean = Boolean(result.flat_hand_mean);
      p.handPose.set(result.hand_pose[0]);
      p.globalOrient.set(result.global_orient[0]);
      p.transl = result.transl[0];
    },
  },
  umetrack: {
    python: "umetrack",
    variants: HANDS,
    toPython(p) {
      return {
        joint_angles: Array.from(p.jointAngles),
        global_orient: Array.from(p.globalOrient),
        transl: p.transl ?? [0, 0, 0],
        hand_scale: p.handScale[0],
      };
    },
    fromPython(p, result) {
      p.jointAngles.set(result.joint_angles[0]);
      p.globalOrient.set(result.global_orient[0]);
      p.handScale[0] = result.hand_scale[0];
      p.transl = result.transl[0];
    },
  },
  mhr: {
    python: "mhr",
    variants: {
      "left-hand": { part: "hand", side: "left" },
      "right-hand": { part: "hand", side: "right" },
      body: { part: "body" },
    },
    // Fit with the pose correctives when the viewer shows them.
    options(p) {
      return { pose_correctives: Boolean(p.poseCorrectives) };
    },
    toPython(p) {
      return {
        model_parameters: Array.from(p.model),
        identity: Array.from(p.identity),
        expression: Array.from(p.expression),
      };
    },
    fromPython(p, result) {
      p.model.set(result.model_parameters[0]);
      if (result.identity) p.identity.set(result.identity[0]);
      if (result.expression) p.expression.set(result.expression[0]);
    },
    clearSurface(p, part) {
      // Identity components: 0..39 body and head, 40..44 hands.
      if (part === "body") p.identity.fill(0);
      else p.identity.fill(0, 40, 45);
    },
  },
  soma: {
    python: "soma",
    variants: {
      "left-hand": { part: "hand", side: "left" },
      "right-hand": { part: "hand", side: "right" },
      body: { part: "body" },
    },
    methodLabels: { soma: "SOMA-X official", "soma-analytic": "SOMA-X official, analytic only" },
    // After an official conversion SOMA-X has the identity of the source model.
    options(p, instance) {
      if (!instance || instance.identity === "soma") return {};
      return { identity: instance.identity, ...(instance.gender ? { gender: instance.gender } : {}) };
    },
    setMethod(instance, method, source) {
      if (method === "fit") return instance.setIdentity("soma");
      return instance.setIdentity(source.model, source.options?.gender ?? null);
    },
    toPython(p) {
      const pose = p.handPose ? { hand_pose: Array.from(p.handPose) } : { body_pose: Array.from(p.bodyPose) };
      return { betas: Array.from(p.betas), ...pose, global_orient: Array.from(p.globalOrient), transl: p.transl ?? [0, 0, 0] };
    },
    fromPython(p, result) {
      p.betas.fill(0);
      p.betas.set(result.betas[0].slice(0, p.betas.length));
      (p.handPose ?? p.bodyPose).set((result.hand_pose ?? result.body_pose)[0]);
      p.globalOrient.set(result.global_orient[0]);
      p.transl = result.transl[0];
    },
  },
  anny: {
    python: "anny",
    // The Python model takes every parameter that the viewer shows.
    variants: {
      "left-hand": { part: "hand", side: "left", options: { local_changes: "all" } },
      "right-hand": { part: "hand", side: "right", options: { local_changes: "all" } },
      body: { part: "body", options: { local_changes: "all", facial_actions: "all" } },
    },
    methodLabels: { anny: "Anny official" },
    setMethod(instance, method, source) {
      const p = instance.params;
      if (method !== "fit") {
        // The official fit finds the phenotypes and the pose only: nothing else is left on.
        const extras = [p.localChanges, p.facialActions].filter((values) => values.some((v) => v !== 0));
        for (const values of extras) values.fill(0);
        return extras.length > 0;
      }
      // The gender is not fitted: it is that of the source model, when that is male or female.
      const value = { male: 0, female: 1 }[source.options?.gender];
      const index = instance.info.phenotype_labels.indexOf("gender");
      if (value === undefined || index < 0 || p.phenotype[index] === value) return false;
      p.phenotype[index] = value;
      return true;
    },
    toPython(p) {
      const pose = p.handPose ? { hand_pose: Array.from(p.handPose) } : { body_pose: Array.from(p.bodyPose) };
      return {
        phenotype: Array.from(p.phenotype),
        local_changes: Array.from(p.localChanges),
        ...(p.facialActions.length ? { facial_actions: Array.from(p.facialActions) } : {}),
        ...pose,
        global_orient: Array.from(p.globalOrient),
        transl: p.transl ?? [0, 0, 0],
      };
    },
    fromPython(p, result) {
      p.phenotype.set(result.phenotype[0]);
      if (result.local_changes) p.localChanges.set(result.local_changes[0]);
      if (result.facial_actions) p.facialActions.set(result.facial_actions[0]);
      (p.handPose ?? p.bodyPose).set((result.hand_pose ?? result.body_pose)[0]);
      p.globalOrient.set(result.global_orient[0]);
      p.transl = result.transl[0];
    },
  },
  gnm: {
    python: "gnm",
    variants: {
      "left-hand": { part: "hand", side: "left" },
      "right-hand": { part: "hand", side: "right" },
      body: { part: "body" },
    },
    toPython(p) {
      const pose = p.handPose ? { hand_pose: Array.from(p.handPose) } : { body_pose: Array.from(p.bodyPose) };
      return {
        identity: Array.from(p.identity),
        ...(p.expression.length ? { expression: Array.from(p.expression) } : {}),
        ...pose,
        global_orient: Array.from(p.globalOrient),
        transl: p.transl ?? [0, 0, 0],
      };
    },
    fromPython(p, result) {
      p.identity.set(result.identity[0]);
      if (result.expression) p.expression.set(result.expression[0]);
      (p.handPose ?? p.bodyPose).set((result.hand_pose ?? result.body_pose)[0]);
      p.globalOrient.set(result.global_orient[0]);
      p.transl = result.transl[0];
    },
    clearSurface(p, part) {
      // All but the lengths of the bones: 61 come first in the body, 21 in a hand.
      p.identity.fill(0, part === "body" ? 61 : 21);
    },
  },
  smpl: {
    python: "smpl",
    variants: bodies("neutral", "male", "female"),
    toPython(p) {
      return {
        betas: Array.from(p.betas),
        body_pose: Array.from(p.bodyPose),
        global_orient: Array.from(p.globalOrient),
        transl: p.transl ?? [0, 0, 0],
      };
    },
    fromPython: bodyFromPython,
  },
  smplh: {
    python: "smplh",
    variants: bodies("male", "female"),
    toPython(p) {
      return {
        betas: Array.from(p.betas),
        body_pose: Array.from(p.bodyPose),
        left_hand_pose: Array.from(p.leftHandPose),
        right_hand_pose: Array.from(p.rightHandPose),
        global_orient: Array.from(p.globalOrient),
        transl: p.transl ?? [0, 0, 0],
      };
    },
    fromPython: bodyFromPython,
  },
  smplx: {
    python: "smplx",
    variants: bodies("neutral", "male", "female"),
    toPython(p) {
      return {
        betas: Array.from(p.betas),
        expression: Array.from(p.expression),
        body_pose: Array.from(p.bodyPose),
        jaw_pose: Array.from(p.jawPose),
        left_hand_pose: Array.from(p.leftHandPose),
        right_hand_pose: Array.from(p.rightHandPose),
        flat_hand_mean: p.flatHandMean,
        global_orient: Array.from(p.globalOrient),
        transl: p.transl ?? [0, 0, 0],
      };
    },
    fromPython(p, result) {
      bodyFromPython(p, result);
      p.flatHandMean = Boolean(result.flat_hand_mean);
      p.jawPose.set(result.jaw_pose[0]);
      p.expression.set(result.expression[0].slice(0, p.expression.length));
    },
  },
};

// HTML and DART are the MANO hand with a texture (and, for DART, a longer wrist): their pose
// and shape are converted as those of MANO.
BRIDGES.html = { ...BRIDGES.mano };
BRIDGES.dart = { ...BRIDGES.mano };
