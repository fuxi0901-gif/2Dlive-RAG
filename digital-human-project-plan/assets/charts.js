(function () {
  // === 读取 CSS 变量 ===
  var style = getComputedStyle(document.documentElement);
  var accent = style.getPropertyValue('--accent').trim() || '#7c5cff';
  var accent2 = style.getPropertyValue('--accent2').trim() || '#f59e0b';
  var accent3 = style.getPropertyValue('--accent3').trim() || '#06b6d4';
  var success = style.getPropertyValue('--success').trim() || '#10b981';
  var ink = style.getPropertyValue('--ink').trim() || '#1a1d29';
  var muted = style.getPropertyValue('--muted').trim() || '#6b7280';
  var rule = style.getPropertyValue('--rule').trim() || '#e6e8ee';
  var bg2 = style.getPropertyValue('--bg2').trim() || '#f3f1fb';

  // === 初始化 Mermaid ===
  if (window.mermaid) {
    try {
      mermaid.initialize({
        startOnLoad: true,
        theme: 'base',
        themeVariables: {
          primaryColor: '#f3f1fb',
          primaryTextColor: '#1a1d29',
          primaryBorderColor: accent,
          lineColor: accent,
          secondaryColor: '#fff3e0',
          tertiaryColor: '#ffffff',
          fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif',
          fontSize: '14px'
        },
        securityLevel: 'loose',
        flowchart: { curve: 'basis', padding: 20 }
      });
    } catch (e) {
      console.warn('Mermaid init failed:', e);
    }
  }

  if (!window.echarts) {
    console.warn('ECharts not loaded');
    return;
  }

  // === 图 2：100 元预算分配饼图 ===
  var costEl = document.getElementById('chart-cost');
  if (costEl) {
    var costChart = echarts.init(costEl, null, { renderer: 'svg' });
    costChart.setOption({
      animation: false,
      tooltip: {
        trigger: 'item',
        appendToBody: true,
        formatter: function (p) {
          return p.name + '<br/>金额：¥' + p.value + '（' + p.percent + '%）';
        },
        backgroundColor: '#ffffff',
        borderColor: rule,
        textStyle: { color: ink, fontSize: 13 }
      },
      legend: {
        orient: 'horizontal',
        bottom: 10,
        left: 'center',
        itemWidth: 12,
        itemHeight: 12,
        textStyle: { color: muted, fontSize: 12 },
        data: ['DeepSeek API', '声音克隆训练', 'AutoDL 备用', '剩余备用金']
      },
      series: [{
        name: '预算分配',
        type: 'pie',
        radius: ['38%', '62%'],
        center: ['50%', '42%'],
        avoidLabelOverlap: true,
        itemStyle: {
          borderColor: '#ffffff',
          borderWidth: 2
        },
        label: {
          show: true,
          formatter: '{b}\n¥{c}',
          color: ink,
          fontSize: 12,
          fontWeight: 500
        },
        labelLine: {
          show: true,
          lineStyle: { color: rule }
        },
        data: [
          { value: 50, name: 'DeepSeek API', itemStyle: { color: accent } },
          { value: 6, name: '声音克隆训练', itemStyle: { color: accent2 } },
          { value: 10, name: 'AutoDL 备用', itemStyle: { color: accent3 } },
          { value: 34, name: '剩余备用金', itemStyle: { color: success } }
        ]
      }]
    });
    window.addEventListener('resize', function () { costChart.resize(); });
  }

  // === 图 3：4 周 MVP 开发甘特图（横向条形） ===
  var ganttEl = document.getElementById('chart-gantt');
  if (ganttEl) {
    var ganttChart = echarts.init(ganttEl, null, { renderer: 'svg' });
    var phases = [
      {
        name: '阶段4：端到端联调 + 延迟优化',
        start: 3, duration: 1, color: accent
      },
      {
        name: '阶段3：声音克隆 + TTS 合成',
        start: 2, duration: 1, color: accent2
      },
      {
        name: '阶段2：RAG 知识库 + LLM 集成',
        start: 1, duration: 1, color: accent3
      },
      {
        name: '阶段1：环境搭建 + Live2D 渲染',
        start: 0, duration: 1, color: success
      }
    ];

    ganttChart.setOption({
      animation: false,
      tooltip: {
        trigger: 'item',
        appendToBody: true,
        formatter: function (p) {
          var d = phases[p.dataIndex];
          return d.name + '<br/>第 ' + (d.start + 1) + ' 周 - 第 ' + (d.start + d.duration) + ' 周';
        },
        backgroundColor: '#ffffff',
        borderColor: rule,
        textStyle: { color: ink, fontSize: 13 }
      },
      grid: {
        left: 200,
        right: 50,
        top: 20,
        bottom: 40
      },
      xAxis: {
        type: 'value',
        min: 0,
        max: 4,
        interval: 1,
        name: '时间线',
        nameLocation: 'end',
        nameTextStyle: { color: muted, fontSize: 12 },
        axisLine: { lineStyle: { color: rule } },
        axisLabel: {
          color: muted,
          fontSize: 12,
          formatter: function (v) { return '第' + (v + 1) + '周'; }
        },
        splitLine: { show: true, lineStyle: { color: rule, type: 'dashed' } }
      },
      yAxis: {
        type: 'category',
        data: phases.map(function (p) { return p.name; }),
        axisLine: { lineStyle: { color: rule } },
        axisTick: { show: false },
        axisLabel: {
          color: ink,
          fontSize: 12,
          fontWeight: 500
        }
      },
      series: [
        {
          name: '偏移',
          type: 'bar',
          stack: 'gantt',
          barWidth: 26,
          silent: true,
          itemStyle: { color: 'transparent' },
          data: phases.map(function (p) {
            return { value: p.start };
          })
        },
        {
          name: '工期',
          type: 'bar',
          stack: 'gantt',
          barWidth: 26,
          data: phases.map(function (p) {
            return {
              value: p.duration,
              itemStyle: {
                color: p.color,
                borderRadius: 6
              }
            };
          }),
          label: {
            show: true,
            position: 'right',
            color: muted,
            fontSize: 11,
            formatter: function (p) {
              var d = phases[p.dataIndex];
              return '第 ' + (d.start + 1) + '-' + (d.start + d.duration) + ' 周';
            }
          }
        }
      ]
    });

    window.addEventListener('resize', function () { ganttChart.resize(); });
  }
})();
