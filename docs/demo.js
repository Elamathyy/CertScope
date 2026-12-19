document.getElementById('highlights').addEventListener('change', event => {
  document.getElementById('regions').hidden = !event.target.checked;
});
