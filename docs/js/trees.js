export function predictRaw(model, features) {
  const known = new Set(model.known_categories);
  let total = model.baseline;
  for (const tree of model.trees) {
    let node = 0;
    while (tree.feature[node] >= 0) {
      const value = features[tree.feature[node]];
      const categories = tree.categories_left[node];
      let goLeft;
      if (categories !== null) {
        if (categories.includes(value)) goLeft = true;
        else if (known.has(value)) goLeft = false;
        else goLeft = tree.missing_left[node] === 1;
      } else {
        goLeft = value <= tree.threshold[node];
      }
      node = goLeft ? tree.left[node] : tree.right[node];
    }
    total += tree.value[node];
  }
  return total;
}
