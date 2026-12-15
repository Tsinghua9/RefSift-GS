// The compact menu uses the same anchors as the desktop navigation.
const topbar = document.querySelector('.topbar');
const menu = topbar.querySelector('.menu');
const links = [...topbar.querySelectorAll('#navigation a')];
const sections = links.map(link => document.getElementById(link.hash.slice(1)));

function setMenu(open) {
  menu.setAttribute('aria-expanded', String(open));
}

menu.addEventListener('click', () => setMenu(menu.getAttribute('aria-expanded') !== 'true'));
document.addEventListener('click', event => {
  if (!topbar.contains(event.target) || event.target.closest('a')) setMenu(false);
});
topbar.addEventListener('focusout', event => {
  if (!topbar.contains(event.relatedTarget)) setMenu(false);
});
topbar.addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    setMenu(false);
    menu.focus();
  }
});
matchMedia('(max-width: 820px)').addEventListener('change', () => setMenu(false));

let current;
function highlightSection() {
  const threshold = topbar.offsetHeight + 36;
  const atEnd = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  let index = -1;
  sections.forEach((section, i) => {
    if (atEnd || section.getBoundingClientRect().top <= threshold) index = i;
  });
  if (links[index] === current) return;
  current?.removeAttribute('aria-current');
  current = links[index];
  current?.setAttribute('aria-current', 'location');
}
window.addEventListener('scroll', highlightSection, {passive: true});
window.addEventListener('resize', highlightSection);

// Size the labels against the visible portion of each image, including after a tab change.
function paintSplit(panel) {
  const range = panel.querySelector('input');
  const percent = range.valueAsNumber;
  const width = panel.clientWidth;
  const left = panel.querySelector('.left');
  const right = panel.querySelector('.right');
  const divider = width * percent / 100;
  panel.style.setProperty('--split', percent + '%');
  range.setAttribute('aria-valuetext', percent + '% Luminance-GS†, ' + (100 - percent) + '% RefSift-GS');
  left.style.visibility = divider < left.offsetWidth + 16 ? 'hidden' : 'visible';
  right.style.visibility = width - divider < right.offsetWidth + 16 ? 'hidden' : 'visible';
}

const sizeObserver = new ResizeObserver(entries => {
  for (const entry of entries) paintSplit(entry.target);
});
function bindSlider(panel) {
  panel.querySelector('input').addEventListener('input', () => paintSplit(panel));
  sizeObserver.observe(panel);
  paintSplit(panel);
}
document.querySelectorAll('.comparison').forEach(bindSlider);

const demo = document.querySelector('#demo');
const tablist = demo.querySelector('[role="tablist"]');
const tabs = [...tablist.querySelectorAll('[role="tab"]')];
const panels = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
function selectTab(index) {
  tabs.forEach((tab, i) => {
    const active = i === index;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    panels[i].hidden = !active;
  });
  panels[index].querySelectorAll('.comparison').forEach(paintSplit);
  highlightSection();
}
function activateTab(index) {
  selectTab(index);
  tabs[index].focus({preventScroll: true});
  if (panels.some(panel => '#' + panel.id === location.hash)) {
    history.replaceState(null, '', '#' + panels[index].id);
  }
}
tabs.forEach((tab, i) => {
  tab.addEventListener('click', () => activateTab(i));
  tab.addEventListener('keydown', event => {
    const next = {
      ArrowLeft: (i + tabs.length - 1) % tabs.length,
      ArrowRight: (i + 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    activateTab(next);
  });
});

// Resolve links to individual datasets even if that panel was previously hidden.
function followDatasetLink() {
  const index = panels.findIndex(panel => '#' + panel.id === location.hash);
  if (index < 0) return;
  selectTab(index);
  demo.scrollIntoView();
}
tablist.hidden = false;
selectTab(0);
window.addEventListener('hashchange', followDatasetLink);
window.addEventListener('load', followDatasetLink);
// Native dialog keeps keyboard focus inside the enlarged view and handles Escape.
const viewer = document.querySelector('#viewer');
const viewerBody = viewer.querySelector('.viewer-body');
const viewerTitle = viewer.querySelector('#viewer-title');
let sourcePanel;
function openViewer(title, content) {
  viewerTitle.textContent = title;
  viewerBody.replaceChildren(content);
  viewer.showModal();
  viewerBody.scrollTo(0, 0);
}
viewer.querySelector('.close').addEventListener('click', () => viewer.close());
viewer.addEventListener('click', event => {
  if (event.target === viewer) viewer.close();
});
viewer.addEventListener('close', () => {
  if (sourcePanel) {
    const large = viewerBody.querySelector('.comparison');
    sizeObserver.unobserve(large);
    sourcePanel.querySelector('input').value = large.querySelector('input').value;
    paintSplit(sourcePanel);
    sourcePanel = null;
  }
  viewerBody.replaceChildren();
});

if (typeof viewer.showModal === 'function') {
  for (const link of document.querySelectorAll('.expand, .inputs a')) {
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.shiftKey || event.altKey || event.metaKey) return;
      event.preventDefault();
      const image = link.querySelector('img').cloneNode();
      image.loading = 'eager';
      image.removeAttribute('width');
      image.removeAttribute('height');
      image.addEventListener('click', e => {
        const x = e.offsetX / image.clientWidth;
        const y = e.offsetY / image.clientHeight;
        image.classList.toggle('full-size');
        viewerBody.scrollTo(x * image.clientWidth - viewerBody.clientWidth / 2,
                            y * image.clientHeight - viewerBody.clientHeight / 2);
      });
      const title = link.getAttribute('aria-label') || link.parentElement.querySelector('figcaption').textContent;
      openViewer(title, image);
    });
  }
  for (const button of document.querySelectorAll('.enlarge')) {
    button.addEventListener('click', () => {
      const scene = button.closest('.scene');
      sourcePanel = scene.querySelector('.comparison');
      const large = sourcePanel.cloneNode(true);
      const image = large.querySelector('img');
      large.style.setProperty('--ratio', image.getAttribute('width') / image.getAttribute('height'));
      large.querySelectorAll('img').forEach(img => { img.loading = 'eager'; });
      large.querySelector('input').value = sourcePanel.querySelector('input').value;
      openViewer(scene.querySelector('h3').innerText, large);
      bindSlider(large);
      large.querySelector('input').focus();
    });
  }
} else {
  document.querySelectorAll('.enlarge').forEach(button => { button.hidden = true; });
}

const copyButton = document.querySelector('#copy');
const citation = document.querySelector('#bibtex');
let resetCopy;

copyButton.addEventListener('click', async () => {
  let copied = false;
  try {
    await navigator.clipboard.writeText(citation.textContent);
    copied = true;
  } catch {
    // Local files and non-secure contexts may lack the Clipboard API.
    const selection = window.getSelection();
    selection.selectAllChildren(citation);
    try {
      copied = document.execCommand('copy');
    } catch {
      // Keep the text selected for manual copying.
    }
    if (copied) selection.removeAllRanges();
  }
  const label = copyButton.querySelector('span');
  label.textContent = copied ? 'Copied' : 'Selected';
  clearTimeout(resetCopy);
  resetCopy = setTimeout(() => { label.textContent = 'Copy'; }, 2200);
});
